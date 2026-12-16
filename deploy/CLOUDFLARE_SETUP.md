# Hosting Locally & Sharing Through a Cloudflare Domain

The **Indoor Spatial Vision** web app (`app/server.py`) runs entirely on your local machine or GPU workstation (keeping your dataset, SQLite database `app_data/labelling.db`, and YOLO weights local) while streaming both **HTTPS REST** and **real-time WebSocket (`wss://`) bounding boxes** through **Cloudflare Tunnel (`cloudflared`)** — with zero router port-forwarding required.

> **Mobile Handheld Bonus:** Because Cloudflare automatically terminates TLS (`https://labels.yourdomain.com`), any smartphone opening your Cloudflare link can stream its **rear camera (`getUserMedia`)** live into the Real-Time Detector as a handheld Matterport-style capture preview and snap frames straight into the shared Labelling Studio!

---

## 1. Install `cloudflared` (Linux / Ubuntu / WSL)

```bash
curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main" | sudo tee /etc/apt/sources.list.d/cloudflared.list
sudo apt-get update && sudo apt-get install -y cloudflared
```

---

## 2. Option A: Share Through Your Own Custom Cloudflare Domain (Recommended)

### Method 1 — Zero-Config Dashboard Token (Fastest)
1. Open the **Cloudflare Zero Trust Dashboard -> Networks -> Tunnels -> Create a tunnel -> Cloudflared**.
2. Name it `indoor-labeller` and copy the `CLOUDFLARE_TUNNEL_TOKEN` string.
3. Under **Public Hostname**, map your subdomain (e.g., `labels.yourdomain.com`) to Service **`HTTP` -> `127.0.0.1:8000`**.
4. Run locally with built-in token protection:
   ```bash
   chmod +x scripts/run_app.sh
   APP_ACCESS_TOKEN="choose-a-team-passcode" \
   CLOUDFLARE_TUNNEL_TOKEN="<PASTE_TOKEN>" \
   ./scripts/run_app.sh --token-tunnel
   ```

### Method 2 — CLI Named Tunnel + `config.yml`
```bash
# 1. Authenticate cloudflared with your Cloudflare domain
cloudflared tunnel login

# 2. Create the named tunnel (prints <TUNNEL_UUID> and credentials path)
cloudflared tunnel create indoor-labeller

# 3. Create the CNAME DNS route on your Cloudflare domain
cloudflared tunnel route dns indoor-labeller labels.yourdomain.com

# 4. Copy and edit the tunnel config
cp deploy/cloudflare_tunnel_config.example.yml deploy/cloudflare_tunnel_config.yml
# Edit deploy/cloudflare_tunnel_config.yml with your <TUNNEL_UUID> and labels.yourdomain.com

# 5. Start local FastAPI server + Cloudflare domain tunnel together
APP_ACCESS_TOKEN="choose-a-team-passcode" ./scripts/run_app.sh --domain-tunnel indoor-labeller
```

---

## 3. Option B: Instant Temporary Share Link (No Custom Domain Needed)

```bash
APP_ACCESS_TOKEN="choose-a-team-passcode" ./scripts/run_app.sh --quick-tunnel
```
`cloudflared` prints an instant `https://<random-words>.trycloudflare.com` URL you can open on any laptop, tablet, or smartphone.

---

## 4. Recommended Security Layers When Sharing Publicly

1. **Built-In App Token (`APP_ACCESS_TOKEN`)**: Setting `APP_ACCESS_TOKEN` gates every REST endpoint (`/api/*`), image file, dataset export, and live WebSocket (`/ws/detect`) behind a modal login prompt stored in `localStorage`.
2. **Cloudflare Zero Trust Access (Optional Enterprise SSO)**: In the Cloudflare Zero Trust Dashboard (**Access -> Applications -> Add an application -> Self-hosted**), protect `labels.yourdomain.com` with Email One-Time Pin, Google, or GitHub SSO so unauthorized traffic is blocked at Cloudflare's edge before reaching your local machine.

---

## 5. Plugging In Your Trained `best.pt` Checkpoint

Copy your trained `best.pt` from your remote GPU training server into `models/tut_indoor_yolo11s.pt` (or keep it in `runs/indoor_detection/<run>/weights/best.pt`):
```bash
scp <user>@<remote-gpu>:/path/to/indoorobjectsdataset/runs/indoor_detection/yolo11s_640_stratified/weights/best.pt ./models/tut_indoor_yolo11s.pt
```
Refresh the web app and select `Custom: tut_indoor_yolo11s.pt` in the top-right **Model** dropdown — both the **Live Real-Time Detector** and the Labelling Studio's **✨ AI Auto-Propose** button switch models immediately without restarting the server.
