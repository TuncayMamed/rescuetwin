// TwinCard: 1080x1350 canvas — user photo | twin thumb | stats | QR.
// Canvas redraw strips EXIF/GPS; user photo never leaves the device.
import { waitRange } from "../ml/waitmath.js";

export async function drawTwinCard(canvas, { userImg, twinThumbUrl, twin, fundedDays, targetDays, chainUrl }) {
  canvas.width = 1080; canvas.height = 1350;
  const ctx = canvas.getContext("2d");
  await document.fonts.ready;

  const twinImg = new Image();
  twinImg.src = twinThumbUrl;
  await twinImg.decode().catch(() => {}); // a 404 thumb must not hang the card

  const cover = (img, x, y, w, h) => {
    if (!img.width || !img.height) return;
    const s = Math.max(w / img.width, h / img.height);
    const iw = img.width * s, ih = img.height * s;
    ctx.drawImage(img, x + (w - iw) / 2, y + (h - ih) / 2, iw, ih);
  };

  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, 1080, 1350);
  // user photo top, twin bottom
  ctx.save(); ctx.beginPath(); ctx.rect(40, 40, 1000, 590); ctx.clip();
  cover(userImg, 40, 40, 1000, 590); ctx.restore();
  ctx.save(); ctx.beginPath(); ctx.rect(40, 650, 1000, 430); ctx.clip();
  cover(twinImg, 40, 650, 1000, 430); ctx.restore();

  ctx.fillStyle = "#fff";
  ctx.font = "bold 64px system-ui, sans-serif";
  ctx.fillText(`${twin.name} — my RescueTwin`, 60, 1180, 720); // QR sits at x>=830
  ctx.font = "44px system-ui, sans-serif";
  const r = waitRange(twin.p, twin.daysListed || 0);
  const wk = (x) => (x >= 14 ? `${Math.round(x / 7)}wk` : `${Math.max(1, Math.round(x))}d`);
  ctx.fillText(`est. wait: ${wk(r.p10)}–${wk(r.p90)} · ${fundedDays}/${targetDays} days funded`, 60, 1250, 720);
  if (twin.pctRank != null) ctx.fillText(`visual match: top ${twin.pctRank}%`, 60, 1310, 720);

  const qr = new Image();
  qr.src = qrPng(chainUrl, 200);
  await qr.decode().catch(() => {});
  ctx.imageSmoothingEnabled = false; // crisp modules, no anti-aliased seams
  if (qr.width) ctx.drawImage(qr, 860 - qr.width / 2, 1220 - qr.height / 2); // centered in the 830-1020 band
  return canvas;
}

// minimal QR via vendored qrcode-generator -> dataURL (drawn to temp canvas).
// Integer cells + 4-module quiet zone — scanners reject edge-to-edge codes.
export function qrPng(text, size) {
  const q = qrcode(0, "M");
  q.addData(text); q.make();
  const n = q.getModuleCount(), quiet = 4, total = n + 2 * quiet;
  const cell = Math.max(1, Math.floor(size / total));
  const c = document.createElement("canvas");
  c.width = c.height = cell * total;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = "#000";
  for (let r = 0; r < n; r++)
    for (let col = 0; col < n; col++)
      if (q.isDark(r, col)) ctx.fillRect((col + quiet) * cell, (r + quiet) * cell, cell, cell);
  return c.toDataURL();
}

export async function shareCard(canvas, filename = "rescuetwin.png") {
  const blob = await new Promise((res) => canvas.toBlob(res, "image/png"));
  const file = new File([blob], filename, { type: "image/png" });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: "My RescueTwin" });
      return "shared";
    } catch (e) { if (e.name === "AbortError") return "cancelled"; }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  return "downloaded";
}
