import { SectionHeading } from "@/components/section-heading";

const processSteps = [
  { number: "01", title: "Locate a face", detail: "OpenCV Haar Cascade" },
  { number: "02", title: "Prepare the frame", detail: "48 × 48 grayscale crop" },
  { number: "03", title: "Estimate a pattern", detail: "CNN class probabilities" },
];

export function AboutSection() {
  return (
    <section aria-labelledby="about-title" className="content-section page-width" id="about">
      <div className="about-layout">
        <SectionHeading
          description="EmoSense is a learning project at the intersection of computer vision and artificial intelligence. It demonstrates one way a trained model can classify visual patterns in a face image."
          eyebrow="ABOUT THE PROJECT"
          id="about-title"
          title="A closer look at expression recognition."
        />
        <div className="about-details">
          <p>
            A webcam frame is converted into a grayscale face crop, then passed to a
            convolutional neural network (CNN). The model returns its most likely expression
            category and confidence for that image.
          </p>
          <p>
            These results describe visible image patterns only. They should not be treated as
            proof of what someone feels, thinks, or intends.
          </p>
          <div aria-label="Expression analysis steps" className="process-list">
            {processSteps.map((step) => (
              <div className="process-step" key={step.number}>
                <span className="process-number">{step.number}</span>
                <div>
                  <strong>{step.title}</strong>
                  <span>{step.detail}</span>
                </div>
                <span aria-hidden="true" className="process-arrow">↗</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
