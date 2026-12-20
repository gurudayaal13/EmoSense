import { Brand } from "@/components/brand";

export function SiteFooter() {
  return (
    <footer className="site-footer">
      <div className="page-width footer-main">
        <div>
          <Brand />
          <p className="footer-tagline">
            Understanding Facial Expressions
            <br />
            Through Artificial Intelligence.
          </p>
        </div>
        <p className="footer-credit">Developed by Team EmoSense.</p>
      </div>
      <div className="page-width footer-bottom">
        <span>© 2026 EmoSense. All rights reserved.</span>
        <a href="#home">Back to top ↑</a>
      </div>
    </footer>
  );
}
