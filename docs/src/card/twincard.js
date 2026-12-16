// TwinCard: 1080x1350 canvas — user photo | twin thumb | stats | QR.
// Canvas redraw strips EXIF/GPS; user photo never leaves the device.
import { waitRange } from "../ml/waitmath.js";

export async function drawTwinCard(canvas, { userImg, twinThumbUrl, twin, fundedDays, targetDays, chainUrl }) {
  canvas.width = 1080; canvas.height = 1350;
  const ctx = canvas.getContext("2d");
  await document.fonts.ready;

  const twinImg = new Image();
  twinImg.src = twinThumbUrl;
  await twinImg.decode();

  const cover = (img, x, y, w, h) => {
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
  ctx.fillText(`${twin.name} — my RescueTwin`, 60, 1180);
  ctx.font = "44px system-ui, sans-serif";
  const r = waitRange(twin.p, twin.daysListed || 0);
  const wk = (x) => (x >= 14 ? `${Math.round(x / 7)}wk` : `${Math.max(1, Math.round(x))}d`);
  ctx.fillText(`est. wait: ${wk(r.p10)}–${wk(r.p90)} · ${fundedDays}/${targetDays} days funded`, 60, 1250);
  if (twin.pctRank != null) ctx.fillText(`visual match: top ${twin.pctRank}%`, 60, 1310);

  const qr = new Image();
  qr.src = qrPng(chainUrl, 200);
  await qr.decode().catch(() => {});
  ctx.drawImage(qr, 830, 1140, 190, 190);
  return canvas;
}

// minimal QR via vendored qrcode-generator -> dataURL (drawn to temp canvas)
export function qrPng(text, size) {
  const q = qrcode(0, "M");
  q.addData(text); q.make();
  const c = document.createElement("canvas");
  const n = q.getModuleCount(); c.width = c.height = size;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = "#000";
  const cell = size / n;
  for (let r = 0; r < n; r++)
    for (let col = 0; col < n; col++)
      if (q.isDark(r, col)) ctx.fillRect(col * cell, r * cell, cell, cell);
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
