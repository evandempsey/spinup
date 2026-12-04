import { useEffect, useState } from "react";
import { Monitor, Moon, Sun } from "lucide-react";

type ThemeChoice = "light" | "dark" | "light dark";

function readTheme(): ThemeChoice {
  try {
    const stored = localStorage.getItem("color-scheme");
    if (stored === "light" || stored === "dark" || stored === "light dark") {
      return stored;
    }
  } catch {
    // ignore storage errors
  }
  return "light";
}

function applyMetaTheme(choice: ThemeChoice) {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) meta.content = choice;
}

/**
 * 3-state Light / Dark / System theme switcher backed by <meta name="color-scheme">
 * and synced across tabs via the window `storage` event.
 */
export function ThemeToggle() {
  const [choice, setChoice] = useState<ThemeChoice>(() => readTheme());
  const [systemDark, setSystemDark] = useState<boolean>(() =>
    typeof window !== "undefined"
      ? window.matchMedia("(prefers-color-scheme: dark)").matches
      : false
  );

  useEffect(() => {
    applyMetaTheme(choice);
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onMq = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    mq.addEventListener("change", onMq);

    const onStorage = (e: StorageEvent) => {
      if (e.key === "color-scheme") {
        const next = readTheme();
        setChoice(next);
        applyMetaTheme(next);
      }
    };
    window.addEventListener("storage", onStorage);
    return () => {
      mq.removeEventListener("change", onMq);
      window.removeEventListener("storage", onStorage);
    };
  }, [choice]);

  const select = (next: ThemeChoice) => {
    setChoice(next);
    applyMetaTheme(next);
    try {
      if (next === "light dark") {
        localStorage.setItem("color-scheme", "light dark");
      } else {
        localStorage.setItem("color-scheme", next);
      }
    } catch {
      // theme still applies even if storage is blocked
    }
  };

  const options: Array<{ id: ThemeChoice; label: string; title: string; icon: typeof Sun }> = [
    { id: "light", label: "Light", title: "Light theme", icon: Sun },
    { id: "dark", label: "Dark", title: "Dark theme", icon: Moon },
    {
      id: "light dark",
      label: "Auto",
      title: `System (currently ${systemDark ? "dark" : "light"})`,
      icon: Monitor,
    },
  ];

  return (
    <div
      role="group"
      aria-label="Color theme"
      className="inline-flex items-center rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-0.5"
    >
      {options.map((opt) => {
        const Icon = opt.icon;
        const active = choice === opt.id;
        return (
          <button
            key={opt.id}
            type="button"
            title={opt.title}
            aria-pressed={active}
            onClick={() => select(opt.id)}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition ${
              active
                ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
