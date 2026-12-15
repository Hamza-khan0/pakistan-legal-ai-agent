const { defineConfig } = require("@playwright/test");
module.exports = defineConfig({
  use: {
    baseURL: "http://127.0.0.1:8766",
    channel: process.env.BROWSER_CHANNEL || undefined,
  },
  webServer: {
    command:
      process.platform === "win32"
        ? "cd .. && .venv\\Scripts\\python.exe -c \"import runpy;runpy.run_path('tests/test_workspace.py',run_name='__main__')\""
        : "cd .. && PYTHONPATH=. python tests/test_workspace.py",
    url: "http://127.0.0.1:8766/api/setup",
    timeout: 90000,
  },
});
