const { test, expect } = require("@playwright/test");
test("intake, clarification, citations, editing, feedback and follow-up", async ({
  page,
}) => {
  const click = (name) =>
    page.getByRole("button", { name, exact: true }).first().click();
  await page.goto("/");
  await page.getByLabel("Username").fill("reviewer");
  await page.getByLabel("Password").fill("local test password");
  await click("Create first account");
  await click("New case");
  await page.getByLabel("Case title").fill("Notice review");
  await click("Save case");
  await click("Documents");
  await page
    .locator("input[type=file]")
    .setInputFiles({
      name: "notice.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("Example"),
    });
  await expect(page.getByRole("link")).toContainText("notice.txt");
  await click("Research");
  const send = async (text) => {
    await page.locator(".composer textarea").fill(text);
    await click("Send");
  };
  await send("Review this notice");
  await expect(page.getByText("When was the notice served?")).toBeVisible();
  await send("On Monday");
  await expect(page.getByText("Open report")).toBeVisible();
  await click("Authorities");
  await click("Example authority");
  await expect(page.locator("blockquote")).toHaveText("Excerpt");
  await click("Reports");
  await page.getByLabel("Report editor").fill("Revised report");
  await click("Save edits");
  await page
    .getByPlaceholder("Explain the correction…")
    .fill("Check service date");
  await click("Record feedback");
  await expect(page.getByText(/reviewer · missed_issue/)).toBeVisible();
  const download = page.waitForEvent("download");
  await click("Markdown");
  expect((await download).suggestedFilename()).toMatch(/\.md$/);
  await click("Research");
  await send("What changed?");
  await expect(page.getByText("Follow-up received")).toBeVisible();
  await click("Reports");
  await expect(page.getByLabel("Report editor")).toHaveValue("Revised report");
});
