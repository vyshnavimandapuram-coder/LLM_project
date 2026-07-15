import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


model = AutoModelForCausalLM.from_pretrained(
    model_name
)
#!pip uninstall -y torchao
#!pip install torchao==0.16.0
import pandas as pd

data = {
    "Question": [
        "What is a hospital?",
        "Who is a healthcare assistant?",
        "What are the primary duties of a healthcare assistant?",
        "Why is hand hygiene important?",
        "What is patient confidentiality?",
        "What is infection control?",
        "What is PPE?",
        "What is the normal body temperature?",
        "What is blood pressure?",
        "What is pulse rate?",
        "What is respiration rate?",
        "What is oxygen saturation (SpO2)?",
        "What is first aid?",
        "What is CPR?",
        "What is an emergency?",
        "What is triage?",
        "What is a patient's medical record?",
        "What is informed consent?",
        "What is a diagnosis?",
        "What is treatment?",
        "What is diabetes?",
        "What is hypertension?",
        "What is hypotension?",
        "What is anemia?",
        "What is dehydration?",
        "What is fever?",
        "What is pain assessment?",
        "What is a wound dressing?",
        "What is sterilization?",
        "What is disinfection?",
        "What is a catheter?",
        "What is IV therapy?",
        "What is medication administration?",
        "What is dosage?",
        "What is a prescription?",
        "Who is a registered nurse?",
        "Who is a physician?",
        "What is surgery?",
        "What is anesthesia?",
        "What is ICU?",
        "What is OPD?",
        "What is the Emergency Room (ER)?",
        "What is patient discharge?",
        "What is rehabilitation?",
        "What is physiotherapy?",
        "What is occupational therapy?",
        "What is mental health?",
        "What is depression?",
        "What is anxiety?",
        "What is dementia?",
        "What is Alzheimer's disease?",
        "What is a stroke?",
        "What is a heart attack?",
        "What is asthma?",
        "What is pneumonia?",
        "What is tuberculosis?",
        "What is COVID-19?",
        "What is cancer?",
        "What is chemotherapy?",
        "What is radiotherapy?",
        "What is dialysis?",
        "What is organ donation?",
        "What is blood donation?",
        "What is a blood transfusion?",
        "What is nutrition?",
        "What is a balanced diet?",
        "What is obesity?",
        "What is BMI?",
        "What is patient safety?",
        "What is medical ethics?",
        "What is empathy?",
        "Why is communication important in healthcare?",
        "Why is teamwork important in hospitals?",
        "What is preventive healthcare?",
        "What is public health?",
        "What is telemedicine?",
        "What is an Electronic Health Record (EHR)?",
        "What is hospice care?",
        "What is palliative care?",
        "What is neonatal care?",
        "What is prenatal care?",
        "What is postnatal care?",
        "What is an allergy?",
        "What is a fracture?",
        "What is a sprain?",
        "What is a burn?",
        "What is shock?",
        "What is health screening?",
        "What is a healthcare assistant's role during patient admission?",
        "How do you communicate with elderly patients?",
        "Why is documentation important?",
        "How do you handle difficult patients?",
        "How do you prevent falls in hospitals?",
        "What is patient-centered care?",
        "How do you measure body temperature?",
        "How do you measure blood pressure?",
        "What is the importance of patient identification?",
        "Why should medicines be stored properly?",
        "What qualities make a good healthcare assistant?",
        "Why do you want to work in healthcare?"
    ],

    "Answer": [
        "A hospital is a healthcare institution that provides medical diagnosis, treatment, and care.",
        "A healthcare assistant supports doctors and nurses in providing patient care.",
        "They assist patients with daily activities, monitor vital signs, and maintain hygiene.",
        "It prevents the spread of infections.",
        "Keeping patient information private and secure.",
        "Practices used to prevent the spread of diseases.",
        "Personal Protective Equipment such as gloves, masks, and gowns.",
        "Approximately 37°C (98.6°F).",
        "The force of blood against artery walls.",
        "The number of heartbeats per minute.",
        "The number of breaths taken per minute.",
        "The percentage of oxygen in the blood.",
        "Immediate care given before professional medical treatment.",
        "Cardiopulmonary Resuscitation used during cardiac arrest.",
        "A condition requiring immediate medical attention.",
        "Sorting patients based on the severity of their condition.",
        "A document containing a patient's medical history.",
        "Permission given by a patient before treatment.",
        "The identification of a disease or condition.",
        "Medical care provided to cure or manage illness.",
        "A disease where blood sugar levels are too high.",
        "High blood pressure.",
        "Low blood pressure.",
        "A condition with low red blood cell levels.",
        "Loss of excessive body fluids.",
        "An increase in body temperature above normal.",
        "Evaluating a patient's level of pain.",
        "Covering a wound to protect it and promote healing.",
        "Complete elimination of microorganisms.",
        "Reducing harmful microorganisms on surfaces.",
        "A tube inserted into the body to drain urine or fluids.",
        "Delivering fluids or medicines through a vein.",
        "Giving medicines safely according to a prescription.",
        "The prescribed amount of medicine.",
        "A doctor's written order for medication.",
        "A licensed nurse who provides patient care.",
        "A qualified medical doctor.",
        "A medical operation to treat disease or injury.",
        "Medication used to prevent pain during surgery.",
        "Intensive Care Unit for critically ill patients.",
        "Outpatient Department where patients receive treatment without admission.",
        "Emergency Room for urgent medical care.",
        "The process of releasing a patient after treatment.",
        "Helping patients recover physical or mental abilities.",
        "Treatment using exercises and physical methods.",
        "Therapy that helps patients perform daily activities.",
        "A person's emotional, psychological, and social well-being.",
        "A mental health disorder causing persistent sadness.",
        "A condition involving excessive fear or worry.",
        "A condition causing memory loss and cognitive decline.",
        "A progressive brain disease causing dementia.",
        "A condition where blood supply to the brain is interrupted.",
        "A blockage of blood flow to the heart muscle.",
        "A chronic disease affecting the airways.",
        "An infection that inflames the lungs.",
        "A bacterial infection mainly affecting the lungs.",
        "A contagious viral respiratory disease.",
        "A disease involving uncontrolled growth of abnormal cells.",
        "Drug treatment used to destroy cancer cells.",
        "Treatment using radiation to destroy cancer cells.",
        "A treatment that filters blood when kidneys fail.",
        "Giving organs to help save another person's life.",
        "Voluntarily donating blood for medical use.",
        "Receiving blood from a donor.",
        "The process of providing essential nutrients to the body.",
        "A diet containing all essential nutrients.",
        "Excess body fat that may affect health.",
        "Body Mass Index, a measure of body weight relative to height.",
        "Preventing harm to patients during healthcare.",
        "Moral principles guiding healthcare professionals.",
        "Understanding and sharing another person's feelings.",
        "It improves patient understanding and safety.",
        "It improves the quality and efficiency of patient care.",
        "Healthcare focused on preventing diseases.",
        "The science of protecting and improving community health.",
        "Providing healthcare services remotely using technology.",
        "A digital version of a patient's medical records.",
        "Care focused on comfort for terminally ill patients.",
        "Care that relieves symptoms of serious illness.",
        "Medical care for newborn babies.",
        "Healthcare provided during pregnancy.",
        "Healthcare provided after childbirth.",
        "An immune system reaction to a substance.",
        "A broken bone.",
        "An injury to a ligament.",
        "Damage to the skin caused by heat, chemicals, or electricity.",
        "A life-threatening condition due to inadequate blood flow.",
        "Medical tests performed to detect diseases early.",
        "They collect patient information and prepare the patient for care.",
        "Speak clearly, patiently, and respectfully.",
        "It ensures continuity and quality of patient care.",
        "Remain calm, listen carefully, and respond professionally.",
        "Keep floors dry, assist with mobility, and use safety rails.",
        "Providing care that respects patient preferences and needs.",
        "Using a digital or mercury thermometer.",
        "Using a sphygmomanometer and stethoscope or digital monitor.",
        "It ensures the correct patient receives the correct treatment.",
        "Proper storage maintains medicine safety and effectiveness.",
        "Compassion, communication, teamwork, patience, and responsibility.",
        "To help people, improve their health, and contribute to quality patient care."
    ]
}

df = pd.DataFrame(data)

print(df)

# Save to CSV
df.to_csv("Hospital_Healthcare_Assistant_100_QA.csv", index=False)
from datasets import load_dataset
df.to_json("train_data.json",orient="records",indent=4)
dataset= load_dataset("json",data_files="train_data.json")
print(dataset)
def formatting(data):
  return{
      "text":f"""### Question: {data["Question"]}
      ### Answer: {data["Answer"]}"""
  }
dataset=dataset["train"].map(formatting)
print(dataset)
tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt["text"],padding="max_length",truncation=True,max_length=128)
  result["labels"]=result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)
from transformers import AutoModelForCausalLM

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

model = AutoModelForCausalLM.from_pretrained(model_name)
from peft import LoraConfig, TaskType, get_peft_model
config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,mlm=False
)
from transformers import TrainingArguments
training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=True
)
trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()
model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")
device=next(model.parameters()).device
prompt="""### Question:
What is CPR?
### Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k: v.to(device)for k,v in inputs.items()}
with torch.no_grad():
  output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))