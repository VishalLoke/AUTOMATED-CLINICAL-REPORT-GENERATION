"""3D ViT  ->  cross-attention resampler (+MLP)  ->  LLM (LoRA)."""
import torch
import torch.nn as nn

from common import build_unetr


class Resampler(nn.Module):
    """Learnable queries cross-attend to the ViT patch tokens, then an MLP
    projects them into the LLM embedding space (cross-attention + MLP)."""

    def __init__(self, vis_dim, out_dim, n_query=64, n_heads=8, n_layers=2):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_query, vis_dim) * 0.02)
        self.ln_kv = nn.LayerNorm(vis_dim)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "ln_q": nn.LayerNorm(vis_dim),
                "attn": nn.MultiheadAttention(vis_dim, n_heads, batch_first=True),
                "ffn": nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, vis_dim * 2),
                                     nn.GELU(), nn.Linear(vis_dim * 2, vis_dim))}))
        self.proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, out_dim),
                                  nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, tok):
        kv = self.ln_kv(tok)
        x = self.q.unsqueeze(0).expand(tok.size(0), -1, -1)
        for l in self.layers:
            h = l["ln_q"](x)
            x = x + l["attn"](h, kv, kv, need_weights=False)[0]
            x = x + l["ffn"](x)
        return self.proj(x)


def load_vit(ckpt, size):
    net = build_unetr(size)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(sd["model"] if "model" in sd else sd)
        print(f"[vit] loaded segmentation-pretrained encoder from {ckpt}")
    else:
        print("[vit] WARNING: random-init encoder (no --seg_ckpt)")
    return net.vit


class BrainVLM(nn.Module):
    def __init__(self, vit, llm, n_query=64, use_vision=True, train_vit=False, vis_dim=768):
        super().__init__()
        self.vit, self.llm = vit, llm
        self.use_vision, self.train_vit, self.n_query = use_vision, train_vit, n_query
        d = llm.config.hidden_size
        self.resampler = Resampler(vis_dim, d, n_query)
        self.type_emb = nn.Parameter(torch.zeros(2, d))
        self.no_prior = nn.Parameter(torch.randn(n_query, d) * 0.02)
        for p in self.vit.parameters():
            p.requires_grad = train_vit

    def train(self, mode=True):
        super().train(mode)
        if not self.train_vit:
            self.vit.eval()
        return self

    def _tokens(self, x):
        with torch.set_grad_enabled(self.train_vit and torch.is_grad_enabled()):
            out = self.vit(x)
            tok = out[0] if isinstance(out, (tuple, list)) else out
        return self.resampler(tok.float())

    def prefix(self, cur, prior, has_prior):
        if not self.use_vision:
            return None
        c = self._tokens(cur) + self.type_emb[0]
        p = (self.no_prior + self.type_emb[1]).unsqueeze(0).expand(cur.size(0), -1, -1)
        idx = has_prior.nonzero().flatten()
        if idx.numel() > 0:
            pp = (self._tokens(prior[idx]) + self.type_emb[1]).to(p.dtype)
            p = p.index_copy(0, idx, pp)
        return torch.cat([c, p], dim=1)

    def forward(self, cur, prior, has_prior, prompt_ids, tgt_ids, tgt_mask):
        emb = self.llm.get_input_embeddings()
        pe, te = emb(prompt_ids), emb(tgt_ids)
        pre = self.prefix(cur, prior, has_prior)
        parts = ([pre.to(pe.dtype)] if pre is not None else []) + [pe, te]
        x = torch.cat(parts, 1)
        B = x.size(0)
        n_ctx = x.size(1) - te.size(1)
        attn = torch.cat([torch.ones(B, n_ctx, dtype=tgt_mask.dtype, device=x.device), tgt_mask], 1)
        labels = torch.cat([torch.full((B, n_ctx), -100, dtype=tgt_ids.dtype, device=x.device),
                            tgt_ids.masked_fill(tgt_mask == 0, -100)], 1)
        return self.llm(inputs_embeds=x, attention_mask=attn, labels=labels).loss

    @torch.no_grad()
    def generate(self, cur, prior, has_prior, prompt_ids, **kw):
        emb = self.llm.get_input_embeddings()
        pe = emb(prompt_ids)
        pre = self.prefix(cur, prior, has_prior)
        x = torch.cat(([pre.to(pe.dtype)] if pre is not None else []) + [pe], 1)
        attn = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        return self.llm.generate(inputs_embeds=x, attention_mask=attn, **kw)

    def vis_state(self):
        """Everything except the (frozen) LLM; the ViT only if it was trained."""
        return {k: v for k, v in self.state_dict().items()
                if not k.startswith("llm.") and (self.train_vit or not k.startswith("vit."))}


def load_llm(name, load_4bit=False):
    """Returns (llm, tokenizer, device, autocast_dtype)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported()
             else torch.float16 if cuda else torch.float32)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        kw["device_map"] = {"": 0}
    try:
        llm = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        llm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)
    if not load_4bit:
        llm = llm.to(dev)
    return llm, tok, dev, dtype
