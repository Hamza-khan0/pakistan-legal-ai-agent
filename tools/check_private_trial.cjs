// Opt-in Windows smoke test. A temporary external link, fake research, real Defender.
// Never uses the normal pilot workspace and never sends a prompt to a provider.
const { chromium } = require("../web/node_modules/@playwright/test");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { createInterface } = require("node:readline");
const path = require("node:path");
const root = path.resolve(__dirname, "..");
if (!process.argv.includes("--live"))
  throw Error("Pass --live to open a temporary HTTPS test link.");

const fixture = String.raw`
import gc, json, runpy, tempfile, time
from pathlib import Path
from legal_ai.pilot_host import Tunnel
engine = runpy.run_path('tests/test_workspace.py')['Engine']()
with tempfile.TemporaryDirectory() as d:
    host = Tunnel()
    try:
        link = host.open(Path(d), engine, relay="${process.argv.includes("--ssh") ? "localhost.run" : "cloudflare"}")
        print(json.dumps([link,host.pilot.password]),flush=True)
        response = input()
        if response:
            if not host.pilot.approve(response):
                raise RuntimeError("Browser approval failed")
            print("Approved",flush=True)
            input()
    finally:
        host.stop()
        time.sleep(1)
        gc.collect()
`;
async function main() {
  const processHost = spawn(
    path.join(root, ".venv/Scripts/python.exe"),
    ["-c", fixture],
    { cwd: root, windowsHide: true, stdio: ["pipe", "pipe", "inherit"] },
  );
  processHost.stdin.on("error", () => {});
  const lines = createInterface({ input: processHost.stdout })[
    Symbol.asyncIterator
  ]();
  let browser;
  try {
    const startup = await lines.next();
    if (startup.done) throw Error("Test server stopped before issuing a link.");
    const [url, password] = JSON.parse(startup.value);
    browser = await chromium.launch({ channel: "chrome", headless: true });
    const page = await browser.newPage();
    page.setDefaultTimeout(120000);
    page.on("response", (r) =>
      console.log(
        "HTTP",
        r.status(),
        new URL(r.url()).pathname.split("/").slice(0, 3).join("/"),
      ),
    );
    page.on("requestfailed", (r) =>
      console.log("Request failed", r.failure()?.errorText),
    );
    page.on("pageerror", (e) => console.log(e.name));
    const resp = await page.goto(url, { timeout: 45000, waitUntil: "commit" });
    assert(resp.ok());
    console.log("HTTPS reached", resp.status());
    console.log("Checking sign-in");
    await page.waitForLoadState("domcontentloaded");
    const click = (name) =>
      page.getByRole("button", { name, exact: true }).first().click();
    await page.getByLabel("Username").fill("lawyer");
    await page.getByLabel("Password").fill(password);
    await click("Sign in");
    const code = await page.locator(".approval").innerText();
    assert.match(code, /^\d{6}$/);
    assert.equal((await page.request.get(url + "/api/cases")).status(), 401);
    processHost.stdin.write(code + "\n");
    assert.equal((await lines.next()).value, "Approved");
    console.log("Host approval complete");
    await click("New case");
    await page.getByLabel("Case title").fill("Synthetic notice");
    await click("Save case");
    await click("Documents");
    console.log("Checking upload");
    await page
      .locator("input[type=file]")
      .setInputFiles({
        name: "notice.txt",
        mimeType: "text/plain",
        buffer: Buffer.from("Example"),
      });
    await page.getByRole("link", { name: "notice.txt" }).waitFor();
    await click("Research");
    async function send(text) {
      await page.locator(".composer textarea").fill(text);
      await click("Send");
    }
    await send("What is missing?");
    await page.getByText("When was the notice served?").waitFor();
    await send("Monday");
    await page.getByText("Open report").waitFor();
    await send("Which facts changed?");
    await page.getByText("Follow-up received").waitFor();
    console.log("Follow-up received");
    await click("Reports");
    await page.getByPlaceholder("Explain the correction…").fill("Check date.");
    await click("Record feedback");
    console.log("Checking feedback");
    await page.getByText(/lawyer · missed_issue/).waitFor();
    await click("Sign out · lawyer");
    await page.getByLabel("Username").waitFor();
    assert.equal((await page.request.get(url + "/api/cases")).status(), 401);
    console.log(
      "PASS: approval, file scan, upload, clarification, report, follow-up, feedback and sign out over HTTPS",
    );
  } finally {
    processHost.stdin.end("\n");
    if (browser) await browser.close();
  }
}
main().catch((e) => {
  console.error(
    e.name,
    e.message.split("\n")[0].replace(/https?:\S+/g, "[link]"),
  );
  process.exitCode = 1;
});
