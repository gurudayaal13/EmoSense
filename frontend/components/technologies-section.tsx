import { SectionHeading } from "@/components/section-heading";

const technologies = [
  {
    name: "Python",
    category: "LANGUAGE",
    description: "The foundation for the AI and backend workflow.",
    symbol: "Py",
  },
  {
    name: "TensorFlow",
    category: "MACHINE LEARNING",
    description: "Loads and runs the existing trained CNN model.",
    symbol: "Tf",
  },
  {
    name: "OpenCV",
    category: "COMPUTER VISION",
    description: "Processes frames and locates face regions.",
    symbol: "Cv",
  },
  {
    name: "CNN",
    category: "MODEL ARCHITECTURE",
    description: "Learns visual features for expression classification.",
    symbol: "Nn",
  },
  {
    name: "React",
    category: "USER INTERFACE",
    description: "Builds the interactive EmoSense website experience.",
    symbol: "Re",
  },
  {
    name: "FastAPI",
    category: "BACKEND API",
    description: "Planned API layer for browser-frame inference.",
    symbol: "Fa",
  },
];

export function TechnologiesSection() {
  return (
    <section
      aria-labelledby="technologies-title"
      className="content-section technologies-section"
      id="technologies"
    >
      <div className="page-width">
        <SectionHeading
          centered
          description="A focused set of tools connects image processing, model inference, and the website experience."
          eyebrow="THE TECHNOLOGY"
          id="technologies-title"
          title="Built across the AI stack."
        />
        <div className="technology-grid">
          {technologies.map((technology, index) => (
            <article className="technology-card" key={technology.name}>
              <div className="technology-card-top">
                <span aria-hidden="true" className="technology-symbol">
                  {technology.symbol}
                </span>
                <span className="technology-index">0{index + 1}</span>
              </div>
              <p className="technology-category">{technology.category}</p>
              <h3>{technology.name}</h3>
              <p className="technology-description">{technology.description}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
