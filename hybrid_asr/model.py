import torch
import torch.nn as nn
import whisper
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

class HybridASRModel(nn.Module):
    def __init__(self, whisper_model_name="base", t5_model_name="Ribin/t5-base_detoxParaphraser", freeze_encoder=True, freeze_decoder=True):
        super().__init__()
        
        # 1. Load Whisper Encoder
        print(f"Loading Whisper model: {whisper_model_name}")
        self.whisper = whisper.load_model(whisper_model_name)
        self.encoder = self.whisper.encoder
        
        # 2. Load T5 Receiver (Decoder + LM Head)
        print(f"Loading T5 model: {t5_model_name}")
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)
        self.decoder = self.t5.decoder
        self.lm_head = self.t5.lm_head
        
        # 3. Define Connector
        # Whisper Base dim = 512
        # T5 Base dim = 768
        self.whisper_dim = self.whisper.dims.n_audio_state
        self.t5_dim = self.t5.config.d_model
        
        print(f"Initializing MLP Connector: {self.whisper_dim} -> 2048 -> {self.t5_dim}")
        self.connector = nn.Sequential(
            nn.Linear(self.whisper_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, self.t5_dim)
        )
        
        # 4. Freeze Components
        # Freeze ALL of Whisper (including its unused decoder)
        if freeze_encoder:
            self._freeze_module(self.whisper)
            
        # Freeze ALL of T5 (including its unused encoder)
        if freeze_decoder:
            self._freeze_module(self.t5)
            
        # Ensure connector is trainable (in case global freeze affected it, though it shouldn't if created after or not passed to freeze)
        # Note: We called freeze on self.whisper and self.t5, not self.
        # So self.connector is safe.
            
    def _freeze_module(self, module):
        for param in module.parameters():
            param.requires_grad = False
            
    def forward(self, mel, input_ids=None, labels=None, attention_mask=None, decoder_attention_mask=None):
        """
        Args:
            mel: (batch, n_mels, time) - Whisper Log-Mel Spectrogram
            input_ids: (batch, seq_len) - OPTIONAL Decoder Input IDs (shifted labels). 
                       If None and labels are provided, T5 will create them.
            labels: (batch, seq_len) - Target Text Token IDs (for training)
        """
        # 1. Encode Audio with Whisper
        # Output: (batch, time, n_audio_state) == (batch, 1500 or 3000, 512)
        enc_out = self.encoder(mel)
        
        # 2. Project to T5 Dimension
        # Output: (batch, time, 768)
        encoder_hidden_states = self.connector(enc_out)
        
        # 3. Wrap in BaseModelOutput
        encoder_outputs = BaseModelOutput(last_hidden_state=encoder_hidden_states)
        
        # 4. Pass to T5 (Handles decoding, loss, etc.)
        outputs = self.t5(
            input_ids=input_ids,
            labels=labels,
            encoder_outputs=encoder_outputs,
            attention_mask=decoder_attention_mask, # For decoder inputs if provided
        )
        
        return outputs

    @property
    def device(self):
        return next(self.parameters()).device

    def generate(self, mel, **kwargs):
        """
        Generate text from audio using T5's generation loop.
        Args:
            mel: (batch, n_mels, time)
            **kwargs: arguments passed to t5.generate (e.g. max_length, num_beams)
        """
        # 1. Encode Audio
        enc_out = self.encoder(mel)
        
        # 2. Project
        encoder_hidden_states = self.connector(enc_out)
        
        # 3. Wrap in BaseModelOutput for T5
        encoder_outputs = BaseModelOutput(last_hidden_state=encoder_hidden_states)
        
        # 4. Generate
        # We pass encoder_outputs to bypass T5's encoder and use our own embeddings
        return self.t5.generate(encoder_outputs=encoder_outputs, **kwargs)
