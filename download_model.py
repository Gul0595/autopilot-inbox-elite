from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

model_id = "microsoft/layoutlmv3-base"

print("Downloading processor...")
processor = LayoutLMv3Processor.from_pretrained(model_id)

print("Downloading model...")
model = LayoutLMv3ForTokenClassification.from_pretrained(model_id)

print("Saving locally...")
processor.save_pretrained("models/layoutlmv3-base")
model.save_pretrained("models/layoutlmv3-base")

print("Done ✅")