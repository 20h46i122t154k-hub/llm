import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

# ==========================================
# 1. トークナイザの準備（MeCab不要・約32,000語）
# ==========================================
tokenizer = AutoTokenizer.from_pretrained("rinna/japanese-gpt2-medium")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

VOCAB_SIZE = tokenizer.vocab_size

# ==========================================
# 2. GPTの構成ブロック（Masked Multi-Head Attention + FFN）
# ==========================================
class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, max_len=128):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # 未来の単語を隠すための下三角行列（Causal Mask）を登録
        mask = torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len)
        self.register_buffer("causal_mask", mask)

    def forward(self, x):
        B, T, C = x.size()  # (バッチサイズ, 文の長さ, 埋め込み次元)

        # Q, K, V を一括計算してヘッドごとに分割
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        Q, K, V = qkv.unbind(dim=2)
        Q = Q.transpose(1, 2)  # (B, num_heads, T, head_dim)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # スケールド・ドット積アテンション
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # ★ GPTの最大の特徴：現在位置より未来のトークンを -inf でマスク
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        
        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)

        # ヘッドを再結合
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class GPTBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, max_len=128):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, max_len)
        self.ln2 = nn.LayerNorm(embed_dim)
        # フィードフォワードネットワーク（MLP）
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, x):
        # Pre-LayerNorm + 残差接続
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

# ==========================================
# 3. ミニGPTモデル本体
# ==========================================
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_heads=4, num_layers=3, max_len=128):
        super().__init__()
        self.max_len = max_len
        # 単語の埋め込み + 位置の埋め込み（Positional Embedding）
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        
        # GPTブロックを複数層積み重ねる
        self.blocks = nn.ModuleList([
            GPTBlock(embed_dim, num_heads, max_len) for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        # 各位置で「次の単語」を予測するための出力層
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.size()
        positions = torch.arange(0, T, device=input_ids.device).unsqueeze(0)

        # 単語ベクトルと位置ベクトルを足し合わせる
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # 全トークン位置のクロスエントロピー誤差を計算
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=20, temperature=0.8):
        self.eval()
        for _ in range(max_new_tokens):
            # 最大長を超えないように切り出し
            idx_cond = input_ids[:, -self.max_len:]
            logits, _ = self(idx_cond)
            # 一番最後の単語の予測スコアだけを取り出す
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            # 確率分布に従って次の1単語をサンプリング
            next_id = torch.multinomial(probs, num_samples=1)
            # 予測した単語を末尾に追加して次のループへ
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids

# ==========================================
# 4. 学習ループ（次の単語を当てるトレーニング）
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MiniGPT(VOCAB_SIZE, embed_dim=128, num_heads=4, num_layers=3).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

# サンプル学習テキスト
texts = [
    "この映画はストーリーが素晴らしくて最後まで感動した。",
    "新しいカフェのケーキは甘さ控えめで最高においしい。",
    "休日は映画館でポップコーンを食べながら映画を見るのが好きだ。",
    "この本は展開が面白くて一気に読み終えてしまった。",
]

# テキストをID列に変換して「入力(x)」と「1つ右にずらした正解(y)」を作成
encoded_texts = [tokenizer.encode(t, add_special_tokens=True) for t in texts]

model.train()
print("ミニGPTの学習を開始します...")
for epoch in range(80):
    total_loss = 0.0
    for ids in encoded_texts:
        if len(ids) < 2:
            continue
        tensor_ids = torch.tensor([ids], device=device)
        x = tensor_ids[:, :-1]  # 最初から最後の手前まで
        y = tensor_ids[:, 1:]   # 2番目から最後まで（1単語ずらし）

        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:2d}/80 | Loss: {total_loss / len(encoded_texts):.4f}")

# ==========================================
# 5. 文章生成テスト（自己回帰生成）
# ==========================================
prompt = "この映画は"
input_ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)

generated_ids = model.generate(input_ids, max_new_tokens=15, temperature=0.5)
generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

print(f"\nプロンプト: 「{prompt}」")
print(f"生成された文章: 「{generated_text}」")
