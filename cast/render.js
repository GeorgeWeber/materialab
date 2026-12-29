// node render.js: turns every SVG beside it into a PNG of the same size.
const fs = require('fs');
process.chdir(__dirname);
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  for (const file of fs.readdirSync('.').filter((f) => f.endsWith('.svg'))) {
    const svg = fs.readFileSync(file, 'utf8');
    const [, width, height] = svg.match(/width="(\d+)" height="(\d+)"/);
    await page.setViewportSize({ width: +width, height: +height });
    await page.setContent(`<style>body{margin:0}</style>${svg}`);
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: file.replace('.svg', '.png'), omitBackground: true });
  }
  await browser.close();
})();
