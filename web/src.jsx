import React, { useState as state, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Scale,
  Plus,
  LogOut,
  Archive,
  ArrowUp,
  FileText,
  BookOpen,
  MessageSquare,
  Files,
  Download,
  Trash2,
  PenLine,
  Upload,
  Search,
} from "lucide-react";
import "./style.css";

async function api(url, method = "GET", data, attempt = 0) {
  const file = data instanceof FormData;
  const res = await fetch("/api/" + url, {
    method,
    headers: {
      "X-Workspace": "1",
      ...(!file && data ? { "Content-Type": "application/json" } : {}),
    },
    body: file ? data : JSON.stringify(data),
  }).catch(() => null);
  // A slow relay can drop requests. Never replay a case change or paid turn.
  if (!res || [502, 503, 504].includes(res.status)) {
    if (method === "GET" && attempt < 3) {
      await new Promise((resolve) => setTimeout(resolve, 1500 * (attempt + 1)));
      return api(url, method, data, attempt + 1);
    }
    throw Error(
      "Connection interrupted. Reload to check the last action before trying again.",
    );
  }
  if (res.status === 401 && url !== "login") {
    if (url !== "cases") location.reload();
    return null;
  }
  const value = await res.json().catch(() => ({
    detail: "Connection interrupted. Check the private link with your host.",
  }));
  if (!res.ok)
    throw Error(
      typeof value.detail === "string"
        ? value.detail
        : "Check the fields and try again.",
    );
  return value;
}
const brand = (
  <div className="brand">
    <Scale /> Daftar
  </div>
);
function Login({ refresh, run }) {
  const [setup, set] = state(null);
  const [code, pending] = state("");
  useEffect(() => {
    run(async () => {
      const setup = await api("setup");
      if (setup?.pending) pending(setup.pending);
      set(setup === true);
    });
  }, []);
  useEffect(() => {
    if (!code) return;
    let cancelled = false,
      timer;
    async function check() {
      await run(async () => {
        const reply = await api("access");
        if (cancelled || !reply) return;
        if (reply.state !== "pending") {
          cancelled = true;
          pending("");
          if (reply.state === "approved") await refresh();
          else
            throw Error("Sign-in expired or declined. Please sign in again.");
        }
      });
      if (!cancelled) timer = setTimeout(check, 2500);
    }
    timer = setTimeout(check, 2500);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [code]);
  return (
    <main className="login">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const data = Object.fromEntries(new FormData(e.target));
          run(async () => {
            const login = await api("login", "POST", {
              ...data,
              create: setup,
            });
            if (login.code) pending(login.code);
            else await refresh();
          });
        }}
      >
        {brand}
        <small>PAKISTAN LEGAL AI</small>
        {code ? (
          <>
            <h1>Confirm this browser</h1>
            <p>
              Tell your host this number by phone. Keep this page open while
              they approve it.
            </p>
            <strong className="approval">{code}</strong>
            <p>Expires in five minutes.</p>
            <button
              type="button"
              onClick={() =>
                run(async () => {
                  await api("logout", "POST");
                  pending("");
                })
              }
            >
              Cancel
            </button>
          </>
        ) : (
          <>
            <h1>{setup ? "Set up your workspace" : "Welcome back"}</h1>
            <label>
              Username
              <input
                name="name"
                autoComplete="username"
                pattern="[a-zA-Z0-9_.\-]{2,48}"
                required
              />
            </label>
            <label>
              Password
              <input
                name="password"
                type="password"
                minLength="12"
                required
                placeholder="At least 12 characters"
                autoComplete={setup ? "new-password" : "current-password"}
              />
            </label>
            <button disabled={setup === null}>
              {setup ? "Create first account" : "Sign in"}
            </button>
          </>
        )}
      </form>
    </main>
  );
}
function PilotUsage() {
  const [usage, setUsage] = state(null);
  useEffect(() => {
    const read = () =>
      api("usage")
        .then(setUsage)
        .catch(() => setUsage(null));
    read();
    const timer = setInterval(read, 10000);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="pilot">
      <strong>Private trial · Pakistan time</strong>
      <p>
        Files are stored encrypted on the host PC. Anthropic processes your
        research. Check every authority before relying on it.
      </p>
      {usage && (
        <>
          <div>
            Cases {usage.today.cases}/{usage.limits.cases} · Starts{" "}
            {usage.today.research}/{usage.limits.research} · Replies{" "}
            {usage.today.followups}/{usage.limits.followups}
          </div>
          <div>
            Est. incl. holds ${(usage.today.cost / 1e6).toFixed(2)} / $
            {usage.budget / 1e6}
          </div>
          {usage.blocked && <strong>Budget paused. Retry tomorrow.</strong>}
        </>
      )}
    </div>
  );
}
function App() {
  const [user, U] = state(undefined),
    [id, I] = state(""),
    [modal, M] = state(null),
    [error, E] = state(""),
    [archive, A] = state(false),
    [filter, F] = state("");
  async function run(fn) {
    E("");
    try {
      await fn();
    } catch (e) {
      E(e.message);
    }
  }
  async function refresh() {
    U(await api("cases"));
  }
  useEffect(() => {
    run(refresh);
  }, []);
  function create() {
    M({ title: "", region: "Sindh" });
  }
  return (
    <>
      {error && (
        <button role="alert" onClick={() => E("")}>
          {error} ×
        </button>
      )}
      {user === undefined ? (
        <p>Opening workspace…</p>
      ) : !user ? (
        <Login run={run} refresh={refresh} />
      ) : (
        <div className="shell">
          <aside>
            {brand}
            <small>PAKISTAN LEGAL AI</small>
            {user.pilot && <PilotUsage />}
            <button className="gold" onClick={create}>
              <Plus />
              New case
            </button>
            <label className="search">
              <Search />
              <input
                placeholder="Find a case"
                value={filter}
                onChange={(e) => F(e.target.value)}
              />
            </label>
            <small>{archive ? "ARCHIVED" : "ACTIVE CASES"}</small>
            <nav>
              {user.cases
                .filter(
                  (c) =>
                    c.archived === archive &&
                    c.title.toLowerCase().includes(filter.toLowerCase()),
                )
                .map((c) => (
                  <button
                    className={id === c.id ? "active" : ""}
                    key={c.id}
                    onClick={() => I(c.id)}
                  >
                    {c.title}
                  </button>
                ))}
            </nav>
            <button onClick={() => A(!archive)}>
              <Archive />
              {archive ? "Active cases" : "Archive"}
            </button>
            <button
              onClick={() =>
                run(async () => {
                  await api("logout", "POST");
                  location.reload();
                })
              }
            >
              <LogOut />
              Sign out · {user.user}
            </button>
          </aside>
          {!id ? (
            <main className="empty">
              <Scale size={52} />
              <h1>Case workspace</h1>
              <p>Open a case or start a new file for research.</p>
              <button onClick={create}>
                New case <Plus />
              </button>
            </main>
          ) : (
            <Case key={id} {...{ user, id, run, refresh }} edit={M} />
          )}
          {modal && (
            <div className="shade">
              <form
                className="modal"
                onSubmit={(e) => {
                  e.preventDefault();
                  const body = Object.fromEntries(new FormData(e.target));
                  run(async () => {
                    const key = await api(
                      modal.id ? "cases/" + modal.id : "cases",
                      modal.id ? "PUT" : "POST",
                      { ...body, archived: !!modal.archived },
                    );
                    await refresh();
                    I(key || modal.id);
                    A(!!modal.archived);
                    M(null);
                  });
                }}
              >
                <h2>{modal.id ? "Case details" : "New case"}</h2>
                <label>
                  Case title
                  <input
                    autoFocus
                    name="title"
                    defaultValue={modal.title}
                    required
                    maxLength="150"
                  />
                </label>
                <label>
                  Jurisdiction
                  <input
                    name="region"
                    defaultValue={modal.region}
                    readOnly={!!modal.id && modal.status !== "new"}
                    required
                  />
                </label>
                <div className="row">
                  <button>Save case</button>
                  <button
                    className="light"
                    type="button"
                    onClick={() => M(null)}
                  >
                    Cancel
                  </button>
                </div>
              </form>
            </div>
          )}
        </div>
      )}
    </>
  );
}

function Case({ user, id, run, refresh, edit }) {
  const [c, C] = state(null),
    [tab, T] = state("Research"),
    [msg, S] = state(""),
    [busy, B] = state(false);
  const url = "cases/" + id;
  const reload = async () => C(await api(url));
  useEffect(() => {
    run(reload);
  }, [user]);
  useEffect(() => {
    if (c?.status === "running") {
      const t = setTimeout(
        () =>
          run(async () => {
            if (user.pilot) {
              const progress = await api(url + "/progress");
              if (progress?.status === "running") {
                C({ ...c, stage: progress.stage });
                return;
              }
            }
            const next = await api(url);
            C(next);
            if (next.status !== "running") await refresh();
          }),
        1200,
      );
      return () => clearTimeout(t);
    }
  }, [c]);
  if (!c) return <main>Opening case…</main>;
  const running = c.status === "running",
    failed = c.status === "failed";
  function action(fn) {
    if (busy) return;
    B(true);
    run(async () => {
      await fn();
      await reload();
      await refresh();
    }).finally(() => B(false));
  }
  return (
    <main>
      <header>
        <div>
          <small>
            {c.region} / {c.status}
          </small>
          <h1>{c.title}</h1>
        </div>
        <div className="row">
          <button className="light" onClick={() => edit(c)}>
            <PenLine />
            Details
          </button>
          <button
            className="light"
            onClick={() =>
              action(() => api(url, "PUT", { ...c, archived: !c.archived }))
            }
          >
            <Archive />
            {c.archived ? "Restore" : "Archive"}
          </button>
        </div>
      </header>
      <div className="tabs">
        {[
          ["Research", MessageSquare],
          ["Documents", Files],
          ["Reports", FileText],
          ["Authorities", BookOpen],
        ].map(([name, Icon]) => (
          <button
            key={name}
            className={tab === name ? "current" : ""}
            onClick={() => T(name)}
          >
            <Icon />
            {name}
          </button>
        ))}
      </div>
      {(running || failed) && (
        <div role="status" className={running ? "loading" : "warning"}>
          {c.stage}
        </div>
      )}
      {tab === "Research" ? (
        <section>
          <div className="thread">
            {!c.messages.length && (
              <>
                <h2>What needs investigating?</h2>
                <p>
                  Add all documents before sending your first message. This
                  locks the files and jurisdiction. Include the facts, client
                  objective and procedural stage.
                </p>
                {user.pilot && (
                  <p>
                    You can add facts in later messages, ask for contrary
                    judgments or request a redraft. Check each source before
                    relying on a result.
                  </p>
                )}
                <button className="light" onClick={() => T("Documents")}>
                  <Files />
                  {c.documents.length} documents
                </button>
              </>
            )}
            {c.messages.map(([from, text], i) => (
              <article key={i}>
                <small>{from}</small>
                <p>{text}</p>
              </article>
            ))}
            {c.reports.length > 0 && (
              <button onClick={() => T("Reports")}>
                Open report <FileText />
              </button>
            )}
          </div>
          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              action(async () => {
                await api(url + "/messages", "POST", {
                  text: failed ? "retry" : msg,
                });
                S("");
              });
            }}
          >
            <textarea
              value={msg}
              onChange={(e) => S(e.target.value)}
              disabled={failed || running}
              placeholder={
                c.status === "waiting"
                  ? "Answer the research questions…"
                  : c.status === "new"
                    ? "Describe this matter…"
                    : "Ask a follow-up or request a revision…"
              }
            />
            <div className="row">
              <span>
                Research sends case material to the configured AI provider. Use
                authorized material only.
              </span>
              <button disabled={busy || running || (!failed && !msg.trim())}>
                {failed ? "Retry" : "Send"}
                <ArrowUp />
              </button>
            </div>
          </form>
        </section>
      ) : tab === "Documents" ? (
        <section>
          <h2>Case documents</h2>
          {user.pilot && (
            <p>
              Upload only what the research needs. Scans use English OCR. Add
              up to 10 files, 500 MB total, before starting research.
            </p>
          )}
          {c.status === "new" ? (
            <label>
              <Upload /> Add a file · PDF, DOCX, text or image · 500 MB max
              <input
                disabled={busy}
                type="file"
                accept=".pdf,.docx,.txt,.md,.jpg,.jpeg,.png"
                onChange={(e) => {
                  const file = e.target.files[0];
                  if (file) {
                    if (file.size > 500 * 1024 ** 2) {
                      e.target.value = "";
                      run(() => { throw Error("Choose a file up to 500 MB."); });
                      return;
                    }
                    const form = new FormData();
                    form.append("file", file);
                    action(() => api(url + "/documents", "POST", form));
                    e.target.value = "";
                  }
                }}
              />
            </label>
          ) : (
            <p>Evidence is locked after intake. Add new facts in Research.</p>
          )}
          {user.pilot && busy && <p role="status">Checking your documents…</p>}
          {c.documents.map((d) => (
            <article className="row" key={d.id}>
              <a href={"/api/" + url + "/documents/" + d.id}>
                {d.name} · {Math.ceil(d.size / 1024)} KB
              </a>
              {c.status === "new" && (
                <button
                  aria-label="Remove document"
                  className="light"
                  onClick={() =>
                    action(() => api(url + "/documents/" + d.id, "DELETE"))
                  }
                >
                  <Trash2 />
                </button>
              )}
            </article>
          ))}
        </section>
      ) : !c.reports.length ? (
        <section>
          Complete a research turn to see reports and authorities.
        </section>
      ) : (
        <Reports {...{ tab, c, user, url, action, run, busy }} />
      )}
    </main>
  );
}

function Reports({ tab, c, user, url, action, run, busy }) {
  const [rid, R] = state(""),
    [draft, D] = state(null),
    [item, H] = state(null);
  const r = c.reports.find((x) => x.id === rid) || c.reports.at(-1),
    path = url + "/reports/" + r.id;
  const value = draft ?? r.edit ?? r.original;
  function download() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob(
        [
          (value !== r.original
            ? "# Edited copy — changes unverified\n\n"
            : "") + value,
        ],
        { type: "text/markdown" },
      ),
    );
    a.download = "report-" + r.id + ".md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <section>
      <select
        aria-label="Report version"
        value={r.id}
        onChange={(e) => {
          R(e.target.value);
          D(null);
          H(null);
        }}
      >
        {c.reports.map((x, i) => (
          <option key={x.id} value={x.id}>
            Report {i + 1} · {x.status}
          </option>
        ))}
      </select>
      {tab === "Authorities" ? (
        <>
          <h2>Source library</h2>
          {Object.entries(r.sources).map(([key, x]) => (
            <button
              key={key}
              className="source"
              onClick={() =>
                run(async () =>
                  H(await api(path + "/source?key=" + encodeURIComponent(key))),
                )
              }
            >
              <BookOpen />
              {x.citation} {x.excluded_only ? "· excluded" : ""}
            </button>
          ))}
          {item && (
            <article>
              <h2>{item.citation}</h2>
              <p>
                {item.provenance?.ref} · {item.page ? "Page " + item.page : ""}{" "}
                · {item.stance} prediction
              </p>
              {item.url && /^https?:\/\//i.test(item.url) && (
                <a href={item.url} target="_blank" rel="noreferrer">
                  Original source ↗
                </a>
              )}
              <blockquote>{item.passage}</blockquote>
              {item.complete_text && (
                <details>
                  <summary>Complete indexed text</summary>
                  <p>{item.complete_text}</p>
                </details>
              )}
            </article>
          )}
        </>
      ) : (
        <>
          <p>
            {value === r.original
              ? "Original report"
              : "Edited copy · changes unverified"}
          </p>
          <textarea
            aria-label="Report editor"
            className="editor"
            value={value}
            onChange={(e) => D(e.target.value)}
          />
          <div className="row">
            <button
              disabled={busy}
              onClick={() => action(() => api(path, "PUT", { text: value }))}
            >
              Save edits
            </button>
            <button className="light" onClick={() => D(r.original)}>
              Restore original
            </button>
            <button className="light" onClick={download}>
              <Download />
              Markdown
            </button>
          </div>
          <form
            key={r.id}
            onSubmit={(e) => {
              e.preventDefault();
              const f = e.target,
                data = Object.fromEntries(new FormData(f));
              action(async () => {
                await api(path + "/feedback", "POST", data);
                f.reset();
              });
            }}
          >
            <h2>Lawyer feedback</h2>
            <p>Corrections refer to the original report.</p>
            <select name="kind">
              {user.kinds.map((k) => (
                <option key={k} value={k}>
                  {k.replaceAll("_", " ")}
                </option>
              ))}
            </select>
            <input
              name="target"
              placeholder="Optional paragraph or authority ID"
            />
            <textarea
              name="text"
              required
              placeholder="Explain the correction…"
            />
            <button disabled={busy}>Record feedback</button>
          </form>
          {r.feedback.map((x, i) => (
            <article key={i}>
              {x.reviewer} · {x.kind} · {x.note}
            </article>
          ))}
        </>
      )}
    </section>
  );
}
if (
  location.protocol !== "https:" &&
  !["localhost", "127.0.0.1"].includes(location.hostname)
) {
  location.replace("https://" + location.host + "/");
} else {
  createRoot(document.getElementById("root")).render(<App />);
}
