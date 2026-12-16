const { defineConfig } = require("@playwright/test");
const baseURL =
  "http://127.0.0.1:" + Number(process.env.DAFTAR_TEST_PORT || 8766);
module.exports = defineConfig({
  use: {
    baseURL,
    channel: process.env.BROWSER_CHANNEL || undefined,
  },
  webServer: {
    command:
      process.platform === "win32"
        ? "cd .. && .venv\\Scripts\\python.exe -c \"import runpy;runpy.run_path('tests/test_workspace.py',run_name='__main__')\""
        : "cd .. && PYTHONPATH=. python tests/test_workspace.py",
    url: baseURL + "/api/setup",
    timeout: 90000,
  },
});
