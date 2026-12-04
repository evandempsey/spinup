export function BrandMark({ active = false }: { active?: boolean }) {
  return (
    <svg
      viewBox="0 0 36 36"
      className="h-9 w-9 shrink-0"
      aria-hidden="true"
      focusable="false"
    >
      <defs>
        <linearGradient id="mh-bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#141821" />
          <stop offset="100%" stopColor="#0b0e14" />
        </linearGradient>
        <linearGradient id="mh-prism" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#34d399" />
          <stop offset="100%" stopColor="#059669" />
        </linearGradient>
      </defs>
      <rect width="36" height="36" rx="10" fill="url(#mh-bg)" />
      <rect
        x="0.75"
        y="0.75"
        width="34.5"
        height="34.5"
        rx="9.25"
        fill="none"
        stroke="white"
        strokeOpacity="0.1"
        strokeWidth="1.5"
      />
      {/* Isometric GPU prism */}
      <path
        d="M18 6.5L28 12.2v11.6L18 29.5 8 23.8V12.2L18 6.5z"
        fill="url(#mh-prism)"
        fillOpacity="0.12"
        stroke="url(#mh-prism)"
        strokeWidth="1.75"
        strokeLinejoin="round"
      />
      {/* Top facet highlight */}
      <path
        d="M18 6.5L28 12.2 18 17.9 8 12.2 18 6.5z"
        fill="#34d399"
        fillOpacity="0.22"
      />
      {/* Internal routing struts */}
      <path
        d="M18 17.9v11.6M28 12.2L18 17.9 8 12.2"
        fill="none"
        stroke="#34d399"
        strokeOpacity="0.7"
        strokeWidth="1.4"
        strokeLinecap="round"
      />
      {/* Active core node */}
      <circle
        cx="18"
        cy="17.9"
        r={active ? "2.8" : "2.2"}
        fill={active ? "#6ee7b7" : "#34d399"}
      />
    </svg>
  );
}
