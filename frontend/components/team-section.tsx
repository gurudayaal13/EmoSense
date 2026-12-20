import { SectionHeading } from "@/components/section-heading";

const team = [
  { name: "Gurudayaal", role: "AI & Machine Learning" },
  { name: "Jeshwant", role: "Backend Development" },
  { name: "Jhon Livina", role: "Frontend / UI Design" },
  { name: "Dhinesh", role: "Research, Documentation & Testing" },
];

export function TeamSection() {
  return (
    <section
      aria-labelledby="team-title"
      className="content-section page-width team-section"
      id="team"
    >
      <SectionHeading
        centered
        description="A four-person team bringing machine learning, engineering, design, and research together."
        eyebrow="THE PEOPLE BEHIND EMOSENSE"
        id="team-title"
        title="Built by a curious team."
      />
      <div className="team-grid">
        {team.map((member) => (
          <article className="team-card" key={member.name}>
            <h3>{member.name}</h3>
            <p>{member.role}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
