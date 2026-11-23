from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("./runs/day37/lora")

id2label = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}
label2id = {v: k for k, v in id2label.items()}
base = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=4,
    id2label=id2label,
    label2id=label2id,
)

model = PeftModel.from_pretrained(base, "./runs/day37/lora")

model.push_to_hub("GVRV/ag_news_lora")
tokenizer.push_to_hub("GVRV/ag_news_lora")