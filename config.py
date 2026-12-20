"""Transparent scenario assumptions for the support-routing simulation."""
DATA_URL = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
DATA_PATH = "data/bitext_customer_support.csv"
RANDOM_STATE = 42
N_MONTE_CARLO = 500
AI_SUCCESS = {"ACCOUNT":0.82,"CANCEL":0.68,"CONTACT":0.35,"DELIVERY":0.82,"FEEDBACK":0.35,"INVOICE":0.80,"ORDER":0.75,"PAYMENT":0.55,"REFUND":0.60,"SHIPPING":0.80,"SUBSCRIPTION":0.88}
CHANNEL_COST = {"AI":0.20,"L1":1.50,"Expert":3.20}
ESCALATION_COST = 2.40
CHANNEL_CAPACITY = {"AI":500,"L1":240,"Expert":90}
