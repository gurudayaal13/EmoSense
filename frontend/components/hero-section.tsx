import Link from "next/link";

export function HeroSection() {
  return (
    <section aria-labelledby="hero-title" className="hero-section page-width" id="home">
      <div className="hero-copy">
        <p className="eyebrow">
          <span aria-hidden="true" className="eyebrow-dot" />
          COMPUTER VISION · EXPRESSION RECOGNITION
        </p>
        <h1 id="hero-title">
          Understand Expressions.
          <span> Explore AI.</span>
        </h1>
        <p className="hero-description">
          EmoSense is an AI project exploring how computer vision and convolutional neural
          networks recognize visible facial-expression patterns.
        </p>
        <div className="hero-actions">
          <Link className="button button-primary" href="/dashboard">
            Try Live Detection <span aria-hidden="true">↗</span>
          </Link>
          <a className="button button-secondary" href="#about">
            Explore Project <span aria-hidden="true">↓</span>
          </a>
        </div>
        <p className="hero-footnote">
          An educational estimate of visible expressions—not a measure of a person&apos;s inner
          emotional state.
        </p>
      </div>

      <div
        aria-label="Illustration of the EmoSense analysis pipeline"
        className="hero-visual"
        role="img"
      >
        <div className="visual-topline">
          <span className="visual-kicker">EMOSENSE / SYSTEM OVERVIEW</span>
          <span className="visual-index">01 — 03</span>
        </div>
        <div aria-hidden="true" className="face-visual">
          <div className="face-orbit face-orbit-outer" />
          <div className="face-orbit face-orbit-inner" />
          <div className="face-crosshair face-crosshair-horizontal" />
          <div className="face-crosshair face-crosshair-vertical" />
          <svg className="face-outline" fill="none" viewBox="0 0 230 280">
            <path
              d="M115 20c-43 0-73 33-73 81v49c0 52 29 99 73 111 44-12 73-59 73-111v-49c0-48-30-81-73-81Z"
              stroke="currentColor"
              strokeWidth="1.5"
            />
            <path d="M75 111c9-7 19-7 28 0M127 111c9-7 19-7 28 0" stroke="currentColor" strokeLinecap="round" strokeWidth="2" />
            <path d="M115 120v45l-13 9h26" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" />
            <path d="M90 197c15 12 35 12 50 0" stroke="currentColor" strokeLinecap="round" strokeWidth="1.5" />
            <path d="M42 130h31m84 0h31M115 20V4m0 257v15" stroke="currentColor" strokeOpacity=".4" />
          </svg>
          <span className="visual-coordinate visual-coordinate-one">48 × 48</span>
          <span className="visual-coordinate visual-coordinate-two">FRAME INPUT</span>
          <span className="face-scan-line" />
        </div>
        <div className="pipeline-row">
          <div>
            <span className="pipeline-number">01</span>
            <span>FRAME</span>
          </div>
          <span aria-hidden="true" className="pipeline-connector" />
          <div>
            <span className="pipeline-number">02</span>
            <span>FACE</span>
          </div>
          <span aria-hidden="true" className="pipeline-connector" />
          <div>
            <span className="pipeline-number">03</span>
            <span>CNN</span>
          </div>
        </div>
        <div className="visual-caption">
          <span>MODEL INPUT</span>
          <strong>48 × 48 grayscale</strong>
          <span className="caption-divider" />
          <span>OUTPUT CLASSES</span>
          <strong>7 expressions</strong>
        </div>
      </div>
    </section>
  );
}
