"""Session 4 homework - solution: mini FAQ semantic search."""
from sentence_transformers import SentenceTransformer, util

FAQ = ["How do I reset my password?", "How can I get a refund?", "Where is my order?",
       "How do I change my email address?", "Do you ship internationally?", "How do I cancel my subscription?",
       "What payment methods do you accept?", "How do I contact support?", "Can I change my delivery address?",
       "Is there a student discount?"]
model = SentenceTransformer("all-MiniLM-L6-v2")
faq_vecs = model.encode(FAQ, normalize_embeddings=True)
while (q := input("\nYour question (blank to quit): ").strip()):
    scores = util.cos_sim(model.encode(q, normalize_embeddings=True), faq_vecs)[0]
    for i in scores.argsort(descending=True)[:3]:
        print(f"  {scores[i]:.2f}  {FAQ[int(i)]}")
