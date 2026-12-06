// Render an animation page (scene.html with window.render(t)) to an MP4.
// Usage: node animations/record.js animations/radius/scene.html out.mp4 [fps] [--stills t1,t2]
//        node animations/record.js scene.html events.json 30 --events
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const path = require("path");

(async () => {
  const [, , scene, out, fpsArg, flag, stillsArg] = process.argv;
  const fps = Number(fpsArg || 30);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1080, height: 1920 } });
  await page.goto("file://" + path.resolve(scene));
  await page.waitForFunction(() => window.ready === true);

  if (flag === "--events") {  // dump event times for the soundtrack
    require("fs").writeFileSync(out, JSON.stringify(await page.evaluate(() => window.EVENTS)));
    await browser.close();
    return;
  }

  if (flag === "--stills") {  // quick previews of single frames
    for (const t of stillsArg.split(",").map(Number)) {
      await page.evaluate(t => window.render(t), t);
      await page.locator("canvas").screenshot({ path: `${out}-${t}.png` });
    }
    await browser.close();
    return;
  }

  const duration = await page.evaluate(() => window.DURATION);
  const ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps),
    "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", out], { stdio: ["pipe", "inherit", "inherit"] });
  const frames = Math.round(duration * fps);
  for (let i = 0; i < frames; i++) {
    const b64 = await page.evaluate(t => {
      window.render(t);
      return document.getElementById("c").toDataURL("image/png").split(",")[1];
    }, i / fps);
    if (!ff.stdin.write(Buffer.from(b64, "base64"))) await new Promise(r => ff.stdin.once("drain", r));
  }
  ff.stdin.end();
  await new Promise(r => ff.on("close", r));
  await browser.close();
  console.log(`Rendered ${frames} frames to ${out}`);
})();
