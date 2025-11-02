import torch
import logging
from transformers import AutoModelForMaskedLM
from transformers import AutoModelForCausalLM
from .encoder import EncoderModel

logger = logging.getLogger(__name__)


class SpladeModel(EncoderModel):
    TRANSFORMER_CLS = AutoModelForMaskedLM

    def encode_query(self, qry):
        qry_out = self.encoder(**qry, return_dict=True).logits
        aggregated_psg_out, _ = torch.max(torch.log(1 + torch.relu(qry_out)) * qry['attention_mask'].unsqueeze(-1), dim=1)
        return aggregated_psg_out
    
    def encode_passage(self, psg):
        # encode passage is the same as encode query
        return self.encode_query(psg)


class SpladeModelForCLM(EncoderModel):
    TRANSFORMER_CLS = AutoModelForCausalLM

    def encode_query(self, qry):
        qry_out = self.encoder(**qry, return_dict=True)
        qry_logits = qry_out.logits
        return self._pooling(qry_logits, qry['attention_mask'])
    
    def encode_passage(self, psg):
        return self.encode_query(psg)

    def _pooling(self, logits, attention_mask):
        # logits:= [batch_size, seq_len, vocab_size]
        if self.pooling in ["last", "eos"]:
            left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
            if left_padding:
                reps = logits[:, -1]
            else:
                sequence_lengths = attention_mask.sum(dim=1) - 1
                batch_size = logits.shape[0]
                reps = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]
        else:
            raise ValueError(f"unknown supported method: {self.pooling}")

        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps
