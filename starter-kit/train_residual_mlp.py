import base64
import time
import numpy as np
import torch
import torch.nn as nn


class ResidualMLP(nn.Module):
    def __init__(self, in_dim=14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def save_weights(out_weights, out_b64, x_mean, x_std, y_mean, y_std, state):
    np.savez(
        out_weights,
        x_mean=x_mean.astype(np.float32),
        x_std=x_std.astype(np.float32),
        y_mean=np.array(y_mean, dtype=np.float32),
        y_std=np.array(y_std, dtype=np.float32),
        W1=state["net.0.weight"].T.astype(np.float32),
        b1=state["net.0.bias"].astype(np.float32),
        W2=state["net.2.weight"].T.astype(np.float32),
        b2=state["net.2.bias"].astype(np.float32),
        W3=state["net.4.weight"].T.astype(np.float32),
        b3=state["net.4.bias"].astype(np.float32),
    )
    with open(out_weights, "rb") as f:
        b64_str = base64.b64encode(f.read()).decode("ascii")
    with open(out_b64, "w", encoding="ascii") as f:
        f.write(b64_str)
    return len(b64_str)


def train_and_export(
    train_path="train_residuals.npz",
    val_path="val_residuals.npz",
    out_weights="residual_mlp_weights.npz",
    out_b64="mlp_weights_b64.txt",
    epochs=30,
    batch_size=1024,
):
    t_start = time.time()
    np.random.seed(42)
    torch.manual_seed(42)

    print(f"[1/4] Dang doc du lieu tu '{train_path}' va '{val_path}'...", flush=True)
    tr = np.load(train_path)
    va = np.load(val_path)
    X_tr, y_tr = tr["X"], tr["y"]
    X_va, y_va = va["X"], va["y"]
    print(
        f"      -> Da nap {X_tr.shape[0]:,} mau Train va {X_va.shape[0]:,} mau Val "
        f"({time.time() - t_start:.1f}s)",
        flush=True,
    )

    print("[2/4] Dang chuan hoa Z-score va chuyen sang Tensor...", flush=True)
    x_mean = X_tr.mean(axis=0)
    x_std = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    y_mean = float(y_tr.mean())
    y_std = float(max(y_tr.std(), 1.0))

    X_tr_t = torch.from_numpy(((X_tr - x_mean) / x_std).astype(np.float32))
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
    X_va_t = torch.from_numpy(((X_va - x_mean) / x_std).astype(np.float32))

    n_samples = X_tr_t.shape[0]
    n_batches = (n_samples + batch_size - 1) // batch_size

    model = ResidualMLP(in_dim=X_tr.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    criterion = nn.HuberLoss(delta=1.0)

    best_rmse = float("inf")
    baseline_rmse = float(np.sqrt(np.mean(y_va ** 2)))
    b64_len = 0

    print(
        f"[3/4] Bat dau huan luyen {epochs} epochs ({n_batches:,} batches/epoch) | "
        f"Baseline Val RMSE = {baseline_rmse:.2f} W/m2",
        flush=True,
    )

    t_train = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        perm = torch.randperm(n_samples)
        running_loss = 0.0

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            pred_va = model(X_va_t).numpy() * y_std + y_mean
            rmse = float(np.sqrt(np.mean((y_va - pred_va) ** 2)))

        saved_flag = ""
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
            b64_len = save_weights(out_weights, out_b64, x_mean, x_std, y_mean, y_std, best_state)
            saved_flag = " [Saved Best]"

        ep_time = time.time() - ep_start
        avg_ep = (time.time() - t_train) / epoch
        eta = avg_ep * (epochs - epoch)
        print(
            f"      Epoch {epoch:02d}/{epochs:02d} | Loss: {running_loss / n_batches:.4f} | "
            f"Val RMSE: {rmse:.2f} W/m2 (Best: {best_rmse:.2f}) | "
            f"{ep_time:.1f}s (Con lai ~{eta:.0f}s){saved_flag}",
            flush=True,
        )

    print(
        f"[4/4] Hoan tat sau {time.time() - t_start:.1f}s! "
        f"Val RMSE: Baseline={baseline_rmse:.2f} W/m2 -> Hybrid MLP={best_rmse:.2f} W/m2",
        flush=True,
    )
    print(f"      Da xuat '{out_weights}' va '{out_b64}' ({b64_len} ky tu).", flush=True)


if __name__ == "__main__":
    train_and_export()