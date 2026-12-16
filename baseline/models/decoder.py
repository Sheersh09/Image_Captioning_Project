"""
models/decoder.py

BahdanauAttention: additive attention over the 49 cached spatial regions
                    produced by EncoderCNN.
DecoderRNN:         word embedding + Bahdanau attention + LSTMCell, run one
                    timestep at a time so a fresh attention context can be
                    computed from the *current* hidden state before each
                    LSTM step. This is exactly why an `nn.LSTMCell` loop is
                    used instead of `nn.LSTM`: `nn.LSTM` consumes a whole
                    sequence in one call and gives no hook to inject a
                    per-timestep context vector in between steps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Fixed special-token convention used throughout the project (see
# data/dataset.py): <pad>=0, <start>=1, <end>=2, <unk>=3. Kept as plain
# defaults here (rather than imported) so this file has zero dependencies
# on the rest of the codebase and can be read/tested in isolation.
PAD_IDX, START_IDX, END_IDX = 0, 1, 2


class BahdanauAttention(nn.Module):
    """Additive (Bahdanau-style) attention over encoder spatial regions.

    Combines the decoder's current hidden state with every cached image
    region to produce a set of attention weights, then collapses the 49
    regions into a single context vector via a weighted sum.
    """

    def __init__(self, encoder_dim: int = 2048, decoder_dim: int = 512,
                 attention_dim: int = 256):
        """
        Args:
            encoder_dim: channel depth of each cached region (2048 for ResNet50).
            decoder_dim: size of the decoder's LSTM hidden state.
            attention_dim: size of the shared projection space where the
                encoder and decoder representations are compared.
        """
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, attention_dim)
        self.decoder_proj = nn.Linear(decoder_dim, attention_dim)
        self.energy_proj = nn.Linear(attention_dim, 1)

    def forward(self, features: torch.Tensor, hidden_state: torch.Tensor):
        """Compute one attention context vector from one decoder hidden state.

        Args:
            features: (batch, 49, encoder_dim) cached spatial image features.
            hidden_state: (batch, decoder_dim) decoder LSTM hidden state h_{t-1}.

        Returns:
            context: (batch, encoder_dim) weighted sum of the 49 regions.
            alpha:   (batch, 49) attention weights (sum to 1 over dim=1) --
                     returned so evaluate.py can plot them as heatmaps.
        """
        # (batch, 49, encoder_dim) -> (batch, 49, attention_dim)
        encoder_att = self.encoder_proj(features)
        # (batch, decoder_dim) -> (batch, attention_dim) -> (batch, 1, attention_dim)
        # The extra middle dim lets this broadcast-add against all 49 regions at once.
        decoder_att = self.decoder_proj(hidden_state).unsqueeze(1)
        # Broadcast (batch, 49, attention_dim) + (batch, 1, attention_dim)
        #        -> (batch, 49, attention_dim)
        energy = torch.tanh(encoder_att + decoder_att)
        # (batch, 49, attention_dim) -> (batch, 49, 1) -> (batch, 49)
        scores = self.energy_proj(energy).squeeze(2)
        alpha = F.softmax(scores, dim=1)  # (batch, 49), one weight per region
        # (batch, 49, encoder_dim) * (batch, 49, 1) -> (batch, 49, encoder_dim)
        # summed over the region dim -> (batch, encoder_dim)
        context = (features * alpha.unsqueeze(2)).sum(dim=1)
        return context, alpha


class DecoderRNN(nn.Module):
    """Word embedding + Bahdanau attention + LSTMCell caption decoder.

    At every timestep: embed the previous word -> attend over the image
    given the current hidden state -> concatenate [embedding ; context] as
    the LSTMCell input -> project the new hidden state to vocabulary logits.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 256,
                 encoder_dim: int = 2048, decoder_dim: int = 512,
                 attention_dim: int = 256, pad_idx: int = PAD_IDX,
                 dropout: float = 0.5):
        """
        Args:
            vocab_size: number of tokens in the vocabulary (incl. specials).
            embed_dim: word embedding size.
            encoder_dim: channel depth of each cached region (2048 for ResNet50).
            decoder_dim: LSTMCell hidden/cell state size.
            attention_dim: size of BahdanauAttention's shared projection space.
            pad_idx: index of <pad>; its embedding row is never updated by
                gradient (nn.Embedding's padding_idx contract).
            dropout: dropout probability applied to the LSTM hidden state
                before the final vocabulary projection. Added after the
                first training run showed clear overfitting (train_loss down
                to 0.48 while val_loss kept rising) -- this regularizes the
                highest-capacity part of the decoder without touching the
                attention mechanism itself. Only active during model.train();
                model.eval() (used in generate_greedy and evaluate.py)
                disables it automatically, so inference is unaffected.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        # Input = [prev word embedding ; attention context], exactly as specified.
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        # Initial (h0, c0) are learned projections of the mean image feature,
        # rather than zeros -- a standard, cheap way to give the LSTM some
        # image grounding before the first attention step even runs.
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, features: torch.Tensor):
        """Derive the LSTMCell's initial (h0, c0) from the mean image feature.

        Args:
            features: (batch, 49, encoder_dim) cached spatial image features.

        Returns:
            h0: (batch, decoder_dim)
            c0: (batch, decoder_dim)
        """
        mean_features = features.mean(dim=1)  # (batch, 49, encoder_dim) -> (batch, encoder_dim)
        h0 = self.init_h(mean_features)  # (batch, decoder_dim)
        c0 = self.init_c(mean_features)  # (batch, decoder_dim)
        return h0, c0

    def forward(self, features: torch.Tensor, captions: torch.Tensor):
        """Teacher-forced forward pass over a whole batch of captions.

        At step t, the TRUE token captions[:, t] is embedded and fed in (teacher
        forcing) to predict captions[:, t+1]. So this produces seq_len-1
        predictions, aligned with targets = captions[:, 1:] in train.py.

        Args:
            features: (batch, 49, encoder_dim) cached spatial image features.
            captions: (batch, seq_len) LongTensor, <start> ... words ... <end>,
                already padded to the batch's max length.

        Returns:
            logits: (batch, seq_len - 1, vocab_size) unnormalized class scores.
            alphas: (batch, seq_len - 1, 49) attention weights per timestep,
                    useful for an attention-regularization term (not used here,
                    since none was specified) or for inspection/plotting.
        """
        batch_size, seq_len = captions.shape
        device = features.device

        # (batch, seq_len) -> (batch, seq_len, embed_dim)
        embeddings = self.embedding(captions)

        h, c = self.init_hidden_state(features)  # (batch, decoder_dim) each

        num_steps = seq_len - 1
        logits = torch.zeros(batch_size, num_steps, self.vocab_size, device=device)
        alphas = torch.zeros(batch_size, num_steps, features.size(1), device=device)

        for t in range(num_steps):
            context, alpha = self.attention(features, h)  # (batch, encoder_dim), (batch, 49)
            # [prev word embedding ; attention context]
            # (batch, embed_dim) cat (batch, encoder_dim) -> (batch, embed_dim + encoder_dim)
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))  # (batch, decoder_dim) each
            step_logits = self.fc_out(self.dropout(h))  # (batch, decoder_dim) -> (batch, vocab_size)

            logits[:, t, :] = step_logits
            alphas[:, t, :] = alpha

        return logits, alphas

    @torch.no_grad()
    def generate_greedy(self, features: torch.Tensor, max_len: int = 20,
                         start_idx: int = START_IDX, end_idx: int = END_IDX):
        """Greedy (argmax) decoding for a SINGLE image, used at evaluation time.

        No teacher forcing here: each predicted word is fed back in as the
        next timestep's input. Runs until <end> is produced or max_len is hit.

        Args:
            features: (1, 49, encoder_dim) cached spatial features for one image.
            max_len: hard cap on generated length (including <start>/<end>).
            start_idx / end_idx: special-token ids (see module-level constants).

        Returns:
            token_ids: python list[int] of generated ids, starting with start_idx
                and including end_idx if generation stopped naturally.
            alphas: (steps, 49) tensor of attention weights, one row per
                generated token, for attention-heatmap visualization.
        """
        assert features.size(0) == 1, "generate_greedy expects a single image (batch=1)"
        device = features.device
        h, c = self.init_hidden_state(features)

        token_ids = [start_idx]
        alphas = []
        input_token = torch.tensor([start_idx], device=device)  # (1,)

        for _ in range(max_len - 1):
            embedding = self.embedding(input_token)  # (1, embed_dim)
            context, alpha = self.attention(features, h)  # (1, encoder_dim), (1, 49)
            lstm_input = torch.cat([embedding, context], dim=1)  # (1, embed_dim + encoder_dim)
            h, c = self.lstm_cell(lstm_input, (h, c))  # (1, decoder_dim) each
            step_logits = self.fc_out(self.dropout(h))  # (1, vocab_size)

            predicted = step_logits.argmax(dim=1)  # (1,)
            token_ids.append(predicted.item())
            alphas.append(alpha.squeeze(0))  # (49,)

            if predicted.item() == end_idx:
                break
            input_token = predicted  # feed prediction back in for the next step

        alphas = torch.stack(alphas, dim=0) if alphas else torch.zeros(0, features.size(1))
        return token_ids, alphas