import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import json
import csv
import time
import pprint
import copy
import os
import random
import numpy as np
import toolbox as tb
import dataloader as dl
from multiscale_operator.operators.gnn_perceiver import GraphPeceiverOperator
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from torch_geometric.nn import GCNConv, global_mean_pool
from omegaconf import DictConfig

# seed設定
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 設定
PTH_ELEMENT_INDEX       = "../data/element_index.csv"
PTH_TEMPLATE_GRAPH      = "../data/template_graph.json"
PTH_GRAPH               = '../data/graph_test'
NUM_ELEMENT             = 2020
NUM_NODE                = 1070
SCALING_FACTOR_A        = 1e+6
NUM_EPOCHS              = 200
LEARNING_RATE           = 1e-4
NUM_DATALIMIT           = 60000
print(f"data dir @{PTH_GRAPH}")

# pyg-data読み込み
data_list,sample_data       = dl.json_to_data(NUM_DATALIMIT,PTH_ELEMENT_INDEX,PTH_GRAPH,PTH_TEMPLATE_GRAPH,NUM_ELEMENT,NUM_NODE)
train_indices, test_indices = train_test_split(range(len(data_list)), test_size=0.2, random_state=SEED)

# 訓練データとテストデータへの分割
train_data_list = [data_list[i] for i in train_indices]
test_data_list  = [data_list[i] for i in test_indices]
train_loader    = DataLoader(train_data_list,batch_size=32,shuffle = True)
test_loader     = DataLoader(test_data_list,batch_size =32,shuffle = False)

# 計算機を設定
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("------------------------------------------------------")
print(f"device : {device}")
print("------------------------------------------------------")

# モデル初期化
dictcfg = {
    'mlp_hidden_layer':3,
    'num_message_passing':5,
}
cfg   = DictConfig(dictcfg)  
model = GraphPeceiverOperator(cfg)
model.init_shapes(sample_data)
model = model.to(device)

# 最適化手法の設定
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ロス保存リストの定義
train_loss_out = []
test_loss_out  = []

start_learn = time.time()
for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0
    
    for train_data in train_loader:
        optimizer.zero_grad()
        out       = model(train_data.to(device))
        scaling_y = SCALING_FACTOR_A * train_data.y
        loss,_    = tb.mse_loss_pyg(out,scaling_y,train_data.batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_loss_out.append(total_loss/len(train_loader))
    
    print(f'Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}')
    if (epoch + 1) % 10 == 0 or epoch == 0:
        torch.save(model.state_dict(), f"../result/weight/{epoch+1}_network_weights.pth")
        model.eval()  
        OutList = []
        IdList  = []
        outlist = []
        idlist  = [] 
        test_loss = 0
        with torch.no_grad():  
            for i,test_data in enumerate(test_loader):
                is_last      = (i == len(test_loader) - 1)
                out          = model(test_data.to(device))  
                scaling_y    = SCALING_FACTOR_A * test_data.y
                loss,eloss   = tb.mse_loss_pyg(out,scaling_y,test_data.batch)
                idlist.append(test_data.individual_id)
                outlist.append(eloss)
                test_loss += loss.item()  # テスト損失の累積
                if is_last:
                    OutList.append(outlist)
                    IdList.append(idlist)
        OutList_cpu = [t.item() for t in tb.flatten_list(OutList)]
        IdList      = tb.flatten_list(IdList)
        tb.write_two_lists_to_csv(IdList,OutList_cpu,f"../result/csv/{epoch+1}_table.csv",("id","loss"))
        test_loss_out.append(test_loss/len(test_loader))
        print(f'Test Loss after epoch {epoch+1}: {test_loss/len(test_loader):.4f}')
    tb.write_list_to_csv(train_loss_out, "../result/csv/loss_train.csv", ("train_loss"))
    tb.write_list_to_csv(test_loss_out, "../result/csv/loss_test.csv", ("test_loss"))
    
end_learn = time.time()
print(f"epoch num  :: {NUM_EPOCHS}")
print(f"learn time :: {end_learn - start_learn}[s]")

# train_csv_path = f"./csv/{varepsilon}/train_learning_curve.csv"  
# test_csv_path  = f"./csv/{varepsilon}/test_learning_curve.csv"  

# with open(train_csv_path, mode='w', newline='', encoding='utf-8') as file:
#     writer = csv.writer(file)
#     writer.writerow(train_loss_out)

# with open(test_csv_path, mode='w', newline='', encoding='utf-8') as file:
#     writer = csv.writer(file)
#     writer.writerow(test_loss_out)