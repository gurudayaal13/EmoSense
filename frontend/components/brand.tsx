import Link from "next/link";

type BrandProps = {
  compact?: boolean;
};

export function Brand({ compact = false }: BrandProps) {
  return (
    <Link aria-label="EmoSense home" className="brand" href="/">
      <span aria-hidden="true" className="brand-mark">
        <svg fill="none" viewBox="0 0 36 36">
          <path
            d="M5 19h5l3-8 6 16 4-11 3 6h5"
            stroke="currentColor"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="2"
          />
          <circle cx="18" cy="18" r="16" stroke="currentColor" strokeOpacity=".3" />
        </svg>
      </span>
      {!compact && (
        <span className="brand-name">
          EMO<span>SENSE</span>
        </span>
      )}
    </Link>
  );
}
