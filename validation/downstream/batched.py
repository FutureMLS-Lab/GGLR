"""Physical request batching with target-only, forward-only likelihood scoring."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from adapter import FrozenMoEMultipleChoiceLM


class BatchedNativeLM(FrozenMoEMultipleChoiceLM):
    def __init__(self, model, tokenizer, evaluation):
        super().__init__(model, tokenizer, evaluation)
        self.max_padded_tokens = int(evaluation["max_padded_tokens"])
        self.projection_chunk_tokens = int(evaluation["projection_chunk_tokens"])
        self.compare_legacy = bool(evaluation["compare_legacy_ce"])
        self.comparisons = []

    def _plans(self, requests):
        order = list(range(len(requests)))
        if self.request_order == "reverse":
            order.reverse()
        group, sequences, longest = [], [], 0
        for index in order:
            _, context, continuation = requests[index]
            sequence = context[-(self.max_length - len(continuation)):] + continuation
            length = max(longest, len(sequence))
            if group and (len(group) >= self.batch_size or length * (len(group) + 1) > self.max_padded_tokens):
                yield group, sequences
                group, sequences, longest = [], [], 0
            group.append(index)
            sequences.append(sequence)
            longest = max(longest, len(sequence))
        if group:
            yield group, sequences

    def _score_batch(self, requests, indices, sequences):
        rows = [torch.tensor(row, device=self.device, dtype=torch.long) for row in sequences]
        inputs = pad_sequence(rows, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        lengths = [len(row) for row in sequences]
        positions = torch.arange(inputs.size(1), device=self.device, dtype=torch.int32)
        mask = positions.unsqueeze(0) < torch.tensor(lengths, device=self.device).unsqueeze(1)
        output = self.model(
            input_ids=inputs, attention_mask=mask,
            position_ids=positions.unsqueeze(0).expand(len(indices), -1),
            use_cache=False, freeze_routing_state=True, is_metrics_probe=True,
            validation_fused_linear_ce=True, output_hidden_states=True, return_dict=True,
        )
        hidden = output.hidden_states[-1]
        owners, offsets, targets, counts = [], [], [], []
        for row, index in enumerate(indices):
            continuation = requests[index][2]
            valid = range(max(1, lengths[row] - len(continuation)), lengths[row])
            count = 0
            for target_position in valid:
                owners.append(row)
                offsets.append(target_position - 1)
                targets.append(sequences[row][target_position])
                count += 1
            counts.append(count)
        owner_ids = torch.tensor(owners, device=self.device, dtype=torch.long)
        prediction_ids = torch.tensor(offsets, device=self.device, dtype=torch.long)
        target_ids = torch.tensor(targets, device=self.device, dtype=torch.long)
        nll = torch.zeros(inputs.shape, device=self.device, dtype=torch.float32)
        wrong = torch.zeros(inputs.shape, device=self.device, dtype=torch.bool)
        for start in range(0, len(targets), self.projection_chunk_tokens):
            end = start + self.projection_chunk_tokens
            r, p, t = owner_ids[start:end], prediction_ids[start:end], target_ids[start:end]
            logits = F.linear(hidden[r, p], self.model.lm_head.weight, self.model.lm_head.bias).float()
            nll[r, p] = torch.logsumexp(logits, dim=-1) - logits.gather(1, t.unsqueeze(1)).squeeze(1)
            wrong[r, p] = logits.argmax(dim=-1) != t
        divisor = torch.tensor(counts, device=self.device, dtype=torch.float32).clamp_min(1)
        means = (nll.sum(dim=-1) / divisor).cpu().tolist()
        greedies = (~wrong.any(dim=-1)).cpu().tolist()
        values = [(-float(mean) * count, bool(greedy)) for mean, count, greedy in zip(means, counts, greedies)]
        if self.compare_legacy:
            for row, index in enumerate(indices):
                labels = rows[row].unsqueeze(0).clone()
                labels[:, :lengths[row] - len(requests[index][2])] = self.model.criterion.ignore_index
                shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], self.model.criterion.ignore_index)), dim=1)
                reference = self.model.criterion(
                    hidden[row:row + 1, :lengths[row]], shifted,
                    self.model.lm_head.weight, self.model.lm_head.bias,
                )
                legacy = -float(reference.item()) * counts[row]
                self.comparisons.append({"request_index": index, "fast": values[row][0], "legacy_same_hidden": legacy})
        return values, counts, lengths, list(inputs.shape)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        results = [None] * len(requests)
        with torch.no_grad(), tqdm(total=len(requests), desc="Batched target-only likelihood", disable=disable_tqdm) as progress:
            for indices, sequences in self._plans(requests):
                values, counts, lengths, shape = self._score_batch(requests, indices, sequences)
                for row, index in enumerate(indices):
                    results[index] = values[row]
                    self.scored_requests += 1
                    self.shifted_targets += counts[row]
                    self.truncated_contexts += int(len(requests[index][1]) + len(requests[index][2]) > self.max_length)
                    self.longest_sequence = max(self.longest_sequence, lengths[row])
                self.execution_trace.append({
                    "call_index": len(self.execution_trace), "request_indices": indices,
                    "input_shape": shape, "input_lengths": lengths,
                    "continuation_lengths": [len(requests[index][2]) for index in indices],
                    "padding_tokens": shape[0] * shape[1] - sum(lengths),
                })
                progress.update(len(indices))
        return results
