from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
import os

# Definisi arsitektur BERT_Arch
class BERT_Arch(nn.Module):
    def __init__(self, bert):
        super(BERT_Arch, self).__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)            # dropout layer
        self.fc = nn.Linear(768, 2)               # layer output (menggunakan fc untuk kesesuaian)
        self.softmax = nn.LogSoftmax(dim=1)       # softmax activation function

    def forward(self, sent_id, mask):             # define the forward pass
        cls_hs = self.bert(sent_id, attention_mask=mask)['pooler_output']
        x = self.dropout(cls_hs)
        x = self.fc(x)                            # output layer
        x = self.softmax(x)                       # apply softmax activation
        return x

# Inisialisasi Flask
app = Flask(__name__)

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained('indobenchmark/indobert-base-p2')

# Inisialisasi model dasar IndoBERT
bert = BertModel.from_pretrained('indobenchmark/indobert-base-p2')

# Muat model yang telah disimpan dalam format .pth
model_path = 'BERT2.pth'  # Gantilah dengan path model .pth yang sesuai
model = BERT_Arch(bert)

# Pastikan model dalam mode evaluasi
model.eval()

# Memuat state_dict dengan weights_only=True untuk menghindari peringatan keamanan
state_dict = torch.load(model_path, weights_only=True)
model.load_state_dict(state_dict)  # Memuat parameter model dari file .pth

# Fungsi prediksi
def predict_news_title(title):
    # Tokenisasi input judul berita
    tokens = tokenizer.encode_plus(
        title,
        max_length=20,
        truncation=True,
        padding='max_length',
        add_special_tokens=True,
        return_tensors='pt'
    )
    
    # Mendapatkan input tensor
    input_ids = tokens['input_ids']
    attention_mask = tokens['attention_mask']
    
    # Prediksi dengan model
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
    
    # Dapatkan hasil prediksi
    _, prediction = torch.max(outputs, dim=1)
    
    # Mapping hasil prediksi ke label
    label_map = {1: 'Berita Hoax', 0: 'Fakta'}
    result = label_map[prediction.item()]
    
    return result

# Route untuk halaman utama
@app.route('/')
def index():
    return render_template('index.html')

# Route untuk menangani prediksi
@app.route('/predict', methods=['POST'])
def predict():
    title = request.form['title']
    result = predict_news_title(title)
    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
