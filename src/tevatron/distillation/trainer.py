import os
import sys
from typing import Optional
import torch
import torch.distributed as dist

from transformers.trainer import Trainer
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from peft import get_peft_model_state_dict

import logging
logger = logging.getLogger(__name__)

class DistilTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super(DistilTrainer, self).__init__(*args, **kwargs)
        self._dist_loss_scale_factor = dist.get_world_size()
        self.world_size = dist.get_world_size()
        self.per_device_train_batch_size = self.args.per_device_train_batch_size

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving model checkpoint to %s", output_dir)
        self.model.save(output_dir)

        if is_deepspeed_zero3_enabled():
            if state_dict is None:
                state_dict = self.model.state_dict()
            prefix = 'hf_model.'
            assert all(
                k.startswith(prefix) or k == "target_label"
                for k in state_dict.keys()
            ), list(state_dict.keys())
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}
            lora_state_dict = get_peft_model_state_dict(self.model.hf_model, state_dict)
            if self.args.process_index <= 0:
                torch.save(lora_state_dict, os.path.join(output_dir, "adapter_model.bin"))
                print(f"Save adapter model at {output_dir}")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the loss for the distillation task.
        """
        features, teacher_scores = inputs
        teacher_scores = teacher_scores.view(self.per_device_train_batch_size, -1)
        teacher_scores = torch.nn.functional.softmax(
            teacher_scores / self.args.teacher_temp, dim=1, 
        )
        student_scores = model(features).scores
        student_scores = student_scores.view(self.per_device_train_batch_size, -1)
        student_scores = torch.nn.functional.log_softmax(
            student_scores / self.args.student_temp, dim=1, 
        )
        loss = torch.nn.functional.kl_div(student_scores, teacher_scores, reduction='batchmean') * (self.args.student_temp ** 2)
        # 1. Check the local loss and create a status tensor. 1.0 for finite, 0.0 for not.
        is_finite_tensor = torch.tensor(1.0 if torch.isfinite(loss) else 0.0, device=loss.device)

        # 2. If in a distributed world, synchronize this status.
        # We use PROD so if even one process has a 0.0, the result will be 0.0 on all processes.
        if dist.is_initialized():
            dist.all_reduce(is_finite_tensor, op=dist.ReduceOp.PRODUCT)

        # 3. Use the SYNCHRONIZED tensor to make the decision.
        # Every process will now enter the same branch of this if/else statement.
        if is_finite_tensor.item() == 1.0:
            # The loss was finite on ALL processes. Return the original loss.
            return loss
        else:
            # The loss was non-finite on AT LEAST ONE process.
            # Log a warning and return a zero loss to skip the update for this batch.
            logger.warning("Loss is not finite on at least one process, returning zero loss for all processes to avoid deadlock.")
            return torch.tensor(0.0, device=loss.device, requires_grad=True)

    def training_step(self, *args):
        return super(DistilTrainer, self).training_step(*args) / self._dist_loss_scale_factor

    def _dist_gather_tensor(self, t: Optional[torch.Tensor]):
        if t is None:
            return None
        t = t.contiguous()

        # prepare storage for gathering tensors
        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        
        # Perform all_gather across all ranks
        dist.all_gather(all_tensors, t)

        # Ensure our local tensor is properly in place (in case all_gather didn’t fill it)
        all_tensors[dist.get_rank()] = t

        # Concatenate along batch (dim=0)
        all_tensors = torch.cat(all_tensors, dim=0)

        return all_tensors