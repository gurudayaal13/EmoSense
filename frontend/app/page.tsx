import { AboutSection } from "@/components/about-section";
import { HeroSection } from "@/components/hero-section";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { TeamSection } from "@/components/team-section";
import { TechnologiesSection } from "@/components/technologies-section";

export default function Home() {
  return (
    <>
      <SiteHeader />
      <main>
        <HeroSection />
        <AboutSection />
        <TechnologiesSection />
        <TeamSection />
      </main>
      <SiteFooter />
    </>
  );
}
