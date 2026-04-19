import pandas as pd
import torch
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

def main():
    df = pd.read_csv("data/test_data.csv")
    print(f"Loaded {len(df)} rows")

    print("Loading M2M100_418M model from local path...")
    model_path = "data/m2m100_418M"
    tokenizer = M2M100Tokenizer.from_pretrained(model_path)
    model = M2M100ForConditionalGeneration.from_pretrained(model_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")

    tokenizer.src_lang = "en"

    def translate_batch(sentences, batch_size=8):
        translations = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            with torch.no_grad():
                generated_tokens = model.generate(
                    **inputs,
                    forced_bos_token_id=tokenizer.get_lang_id("mr"),
                    max_length=256
                )
            batch_translations = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            translations.extend(batch_translations)
            print(f"  Translated {min(i+batch_size, len(sentences))}/{len(sentences)}")
        return translations

    print("\nTranslating sent_written (broken source)...")
    broken_translations = translate_batch(df["sent_written"].tolist())

    print("\nTranslating sent_meant (clean source)...")
    clean_translations = translate_batch(df["sent_meant"].tolist())

    df["mt_broken"] = broken_translations
    df["mt_clean"] = clean_translations
    df.to_csv("translations/translations.csv", index=False)

    print(f"\nTranslations saved to translations/translations.csv")
    for i in range(min(3, len(df))):
        print(f"\n--- Row {i+1} ---")
        print(f"  Broken src:  {df['sent_written'][i][:80]}")
        print(f"  MT broken:   {df['mt_broken'][i][:80]}")
        print(f"  Clean src:   {df['sent_meant'][i][:80]}")
        print(f"  MT clean:    {df['mt_clean'][i][:80]}")
        print(f"  Reference:   {df['gt'][i][:80]}")

if __name__ == "__main__":
    main()
