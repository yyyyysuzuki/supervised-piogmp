import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool, SAGPooling
from torch_geometric.utils import to_networkx
import csv


class APredictorNet(torch.nn.Module):
    def __init__(self, in_channels=7, hidden_channels_1=128, hidden_channels_2 = 64, out_channels=1):
        super().__init__()
        self.convs = torch.nn.ModuleList()

        self.convs.append(GCNConv(in_channels, hidden_channels_1))
        self.convs.append(GCNConv(hidden_channels_1, hidden_channels_2))
        self.convs.append(GCNConv(hidden_channels_2,hidden_channels_1))
        self.convs.append(GCNConv(hidden_channels_1,out_channels))

    def forward(self, x, edge_index):
        for i in range(len(self.convs) - 1):
            x = self.convs[i](x, edge_index)
            x = F.leaky_relu(x)
            x = F.dropout(x, p=0.3, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


class GCNModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel, self).__init__()
        
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
        x = self.convs[-1](x, edge_index)
        x = F.relu(x)
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x
    
class GCNModel_LeakyReLU(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_LeakyReLU, self).__init__()
        
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.leaky_relu(x, negative_slope=0.01)
        x = self.convs[-1](x, edge_index)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x

class GCNModel_LeakyReLU_bn(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_LeakyReLU_bn, self).__init__()
        
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.bns = torch.nn.ModuleList([
            torch.nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)
        ])

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        for i,conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)  
            x = F.leaky_relu(x, negative_slope=0.01)
        x = self.convs[-1](x, edge_index)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x
    
class GCNModel_LeakyReLU_bn_MaxPool(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_LeakyReLU_bn_MaxPool, self).__init__()
        
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.bns = torch.nn.ModuleList([
            torch.nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)
        ])

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        for i,conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)  
            x = F.leaky_relu(x, negative_slope=0.01)
        x = self.convs[-1](x, edge_index)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = global_max_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x
    
class GCNModel_Tanh_bn_MaxPool(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_Tanh_bn_MaxPool, self).__init__()
        
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.bns = torch.nn.ModuleList([
            torch.nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)
        ])

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        for i,conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)  
            x = torch.tanh(x)
        x = self.convs[-1](x, edge_index)
        x = torch.tanh(x)
        x = global_max_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x

class GCNModel_LeakyReLU_bn_SAGPool(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_pool_nodes, num_layers, ro_hidden_channels):
        super(GCNModel_LeakyReLU_bn_SAGPool, self).__init__()
        self.out_channels   = out_channels
        self.num_pool_nodes = num_pool_nodes

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, self.out_channels))

        self.bns = torch.nn.ModuleList([
            torch.nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)
        ])
        self.pool = SAGPooling(self.out_channels, ratio=self.num_pool_nodes)  # 50%のノードを残す
        self.fc1 = torch.nn.Linear(self.out_channels*self.num_pool_nodes, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        for i,conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)  
            x = F.leaky_relu(x, negative_slope=0.01)
        x = self.convs[-1](x, edge_index)
        x = F.leaky_relu(x, negative_slope=0.01)
        x,_,_,_,_,_ = self.pool(x,edge_index,None,batch)
        x = x.view(-1,self.out_channels*self.num_pool_nodes)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

class GCNModel_visualize(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_visualize, self).__init__()
        
        self.numlastLayer = out_channels

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data,coordinate,fn):
        edge_index = data.edge_index
        batch      = data.batch

        for conv in self.convs[:-1]:
            data.x = conv(data.x, edge_index)
            data.x = F.relu(data.x)
        data.x = self.convs[-1](data.x, edge_index)
        data.x = F.relu(data.x)
        
        self.check_x(data.x,fn)
        self.visualize_allchanel_graph(data,coordinate,fn)

        data.x = global_mean_pool(data.x,batch)
        data.x = self.fc1(data.x)  
        data.x = self.fc2(data.x)
        return data.x
    
    def check_x(self,x,fn):
        mean = torch.mean(x,dim=0)
        #print(f"列ごとの分散 : {mean}")
        variance = torch.var(x,dim=0,unbiased=False)
        #print(f"列ごとの分散 : {variance}")
        with open(f"{fn}_check_x.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            writer.writerow(mean.detach().cpu().numpy())
            writer.writerow(variance.detach().cpu().numpy())

    def visualize_allchanel_graph(self,data,coordinate,fn):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        for i in range(self.numlastLayer):
            node_colors = [attrs['x'][i] for _, attrs in G.nodes(data=True)]
            sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            #print(G._node)
            plt.figure(figsize=(15, 15))
            nx.draw_networkx(
                G,
                pos = coordinate,
                with_labels=False,
                node_color=node_colors,
                cmap=plt.cm.rainbow,
                node_size=23,
                font_size=10
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=plt.gca())

            # 余白調整
            plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            plt.savefig(f"./weight/{fn}/{i}_lastlayer.png")
            plt.close()

class GCNModel_LeakyReLU_visualize(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_LeakyReLU_visualize, self).__init__()
        
        self.numlastLayer = out_channels

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data,coordinate,fn):
        edge_index = data.edge_index
        batch      = data.batch

        for conv in self.convs[:-1]:
            data.x = conv(data.x, edge_index)
            data.x = F.leaky_relu(data.x, negative_slope=0.01)
        data.x = self.convs[-1](data.x, edge_index)
        data.x = F.leaky_relu(data.x, negative_slope=0.01)
        
        self.check_x(data.x,fn)
        self.visualize_allchanel_graph(data,coordinate,fn)

        data.x = global_mean_pool(data.x,batch)
        data.x = self.fc1(data.x)  
        data.x = self.fc2(data.x)
        return data.x
    
    def check_x(self,x,fn):
        mean = torch.mean(x,dim=0)
        #print(f"列ごとの分散 : {mean}")
        variance = torch.var(x,dim=0,unbiased=False)
        #print(f"列ごとの分散 : {variance}")
        with open(f"{fn}_check_x.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            writer.writerow(mean.detach().cpu().numpy())
            writer.writerow(variance.detach().cpu().numpy())

    def visualize_allchanel_graph(self,data,coordinate,fn):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        for i in range(self.numlastLayer):
            node_colors = [attrs['x'][i] for _, attrs in G.nodes(data=True)]
            sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            #print(G._node)
            plt.figure(figsize=(15, 15))
            nx.draw_networkx(
                G,
                pos = coordinate,
                with_labels=False,
                node_color=node_colors,
                cmap=plt.cm.rainbow,
                node_size=23,
                font_size=10
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=plt.gca())

            # 余白調整
            plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            plt.savefig(f"./weight/{fn}/{i}_lastlayer.png")
            plt.close()

class GCNModel_LeakyReLU_bn_visualize(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, ro_hidden_channels):
        super(GCNModel_LeakyReLU_bn_visualize, self).__init__()
        
        self.numlastLayer = out_channels

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.bns = torch.nn.ModuleList([
            torch.nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)
        ])

        self.fc1 = torch.nn.Linear(out_channels, ro_hidden_channels)
        self.fc2 = torch.nn.Linear(ro_hidden_channels,1)  
        
    def forward(self, data,coordinate,fn):
        edge_index = data.edge_index
        batch      = data.batch

        for i,conv in enumerate(self.convs[:-1]):
            data.x = conv(data.x, edge_index)
            data.x = self.bns[i](data.x)  
            data.x = F.leaky_relu(data.x, negative_slope=0.01)
        data.x = self.convs[-1](data.x, edge_index)
        data.x = F.leaky_relu(data.x, negative_slope=0.01)
        
        self.check_x(data.x,fn)
        self.visualize_allchanel_graph(data,coordinate,fn)

        data.x = global_mean_pool(data.x,batch)
        data.x = self.fc1(data.x)  
        data.x = self.fc2(data.x)
        return data.x
    
    def check_x(self,x,fn):
        mean = torch.mean(x,dim=0)
        #print(f"列ごとの分散 : {mean}")
        variance = torch.var(x,dim=0,unbiased=False)
        #print(f"列ごとの分散 : {variance}")
        with open(f"{fn}_check_x.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            writer.writerow(mean.detach().cpu().numpy())
            writer.writerow(variance.detach().cpu().numpy())

    def visualize_allchanel_graph(self,data,coordinate,fn):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        for i in range(self.numlastLayer):
            node_colors = [attrs['x'][i] for _, attrs in G.nodes(data=True)]
            sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            #print(G._node)
            plt.figure(figsize=(15, 15))
            nx.draw_networkx(
                G,
                pos = coordinate,
                with_labels=False,
                node_color=node_colors,
                cmap=plt.cm.rainbow,
                node_size=23,
                font_size=10
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=plt.gca())

            # 余白調整
            plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            plt.savefig(f"./weight/{fn}/{i}_lastlayer.png")
            plt.close()

class MeshNetwork(torch.nn.Module):
    def __init__(self):
        super(MeshNetwork, self).__init__()
        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(505, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, data):
        edge_index = data.edge_index
        batch = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x
    
class MeshNetwork_v1(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(5, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(505, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x

class MeshNetwork_v1_visualize(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(5, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(505, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, data, coordinate):
        batch = data.batch
        data.x = F.relu(self.conv1(data.x, data.edge_index))
        data.x = F.relu(self.conv2(data.x, data.edge_index))
        data.x = F.relu(self.conv3(data.x, data.edge_index))
        data.x = F.relu(self.conv4(data.x, data.edge_index))
        data.x = F.relu(self.conv5(data.x, data.edge_index))
        data.x = F.relu(self.conv6(data.x, data.edge_index))
        data.x = F.relu(self.conv7(data.x, data.edge_index))
        data.x = F.relu(self.conv8(data.x, data.edge_index))
        data.x = F.relu(self.conv9(data.x, data.edge_index))
        data.x = F.relu(self.conv10(data.x, data.edge_index))
        data.x = F.relu(self.conv11(data.x, data.edge_index))
        self.check_x(data.x)
        self.visualize_allchanel_graph(data,coordinate)
        data.x = global_mean_pool(data.x,batch)
        data.x = self.fc1(data.x)  
        data.x = self.fc2(data.x)
        return data.x

    def visualize_graph(self,data,coordinate,ch,title):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        node_colors = [attrs['x'][ch] for _, attrs in G.nodes(data=True)]
        sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
        #print(G._node)
        plt.figure(figsize=(15, 15))
        nx.draw_networkx(
            G,
            pos = coordinate,
            with_labels=False,
            node_color=node_colors,
            cmap=plt.cm.rainbow,
            node_size=23,
            font_size=10
        )
        sm.set_array([])
        cbar = plt.colorbar(sm)
        cbar.set_label("Node Attribute 'x'", rotation=270, labelpad=15)
        # 余白調整
        plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
        plt.savefig(f"{title}.png")
        plt.close()

    def visualize_allchanel_graph(self,data,coordinate):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        for i in range(505):
            node_colors = [attrs['x'][i] for _, attrs in G.nodes(data=True)]
            sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            #print(G._node)
            plt.figure(figsize=(15, 15))
            nx.draw_networkx(
                G,
                pos = coordinate,
                with_labels=False,
                node_color=node_colors,
                cmap=plt.cm.rainbow,
                node_size=23,
                font_size=10
            )
            sm.set_array([])
            cbar = plt.colorbar(sm)
            # 余白調整
            plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            plt.savefig(f"./img/11_{i}.png")
            plt.close()
        

    def check_x(self,x):
        mean = torch.mean(x,dim=0)
        #print(f"列ごとの分散 : {mean}")
        variance = torch.var(x,dim=0,unbiased=False)
        #print(f"列ごとの分散 : {variance}")
        with open("check_x.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            writer.writerow(mean.detach().cpu().numpy())
            writer.writerow(variance.detach().cpu().numpy())

class MeshNetwork_v2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(5, 8)
        self.conv2 = GCNConv(8,8)
        self.conv3 = GCNConv(8,16)
        self.conv4 = GCNConv(16,16)
        self.conv5 = GCNConv(16,32)
        self.conv6 = GCNConv(32,32)
        self.conv7 = GCNConv(32,64)
        self.conv8 = GCNConv(64,64)
        self.conv9 = GCNConv(64,128)
        self.conv10 = GCNConv(128,256)
        self.conv11 = GCNConv(256,512)
    
        self.fc1 = torch.nn.Linear(512, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x
    
class MeshNetwork_v2_visualize(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(5, 8)
        self.conv2 = GCNConv(8,8)
        self.conv3 = GCNConv(8,16)
        self.conv4 = GCNConv(16,16)
        self.conv5 = GCNConv(16,32)
        self.conv6 = GCNConv(32,32)
        self.conv7 = GCNConv(32,64)
        self.conv8 = GCNConv(64,64)
        self.conv9 = GCNConv(64,128)
        self.conv10 = GCNConv(128,256)
        self.conv11 = GCNConv(256,512)
    
        self.fc1 = torch.nn.Linear(512, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, data, coordinate):
        batch = data.batch
        data.x = F.relu(self.conv1(data.x, data.edge_index))
        data.x = F.relu(self.conv2(data.x, data.edge_index))
        data.x = F.relu(self.conv3(data.x, data.edge_index))
        data.x = F.relu(self.conv4(data.x, data.edge_index))
        data.x = F.relu(self.conv5(data.x, data.edge_index))
        self.visualize_allchanel_graph(data,coordinate)
        data.x = F.relu(self.conv6(data.x, data.edge_index))
        data.x = F.relu(self.conv7(data.x, data.edge_index))
        data.x = F.relu(self.conv8(data.x, data.edge_index))
        data.x = F.relu(self.conv9(data.x, data.edge_index))
        data.x = F.relu(self.conv10(data.x, data.edge_index))
        data.x = F.relu(self.conv11(data.x, data.edge_index))
        self.check_x(data.x)
        #self.visualize_graph(data,coordinate,3,"11")
        #self.visualize_graph(data,coordinate,10,"11_10")
        #self.visualize_graph(data,coordinate,53,"11_53")
        #self.visualize_allchanel_graph(data,coordinate)
        #self.visualize_graph(data,coordinate,124,"11_124")
        y = global_mean_pool(data.x,batch)
        y = self.fc1(y)  
        y = self.fc2(y)
        return y
    
    def visualize_graph(self,data,coordinate,ch,title):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        node_colors = [attrs['x'][ch] for _, attrs in G.nodes(data=True)]
        sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
        #print(G._node)
        plt.figure(figsize=(15, 15))
        nx.draw_networkx(
            G,
            pos = coordinate,
            with_labels=False,
            node_color=node_colors,
            cmap=plt.cm.rainbow,
            node_size=23,
            font_size=10
        )
        sm.set_array([])
        cbar = plt.colorbar(sm)
        cbar.set_label("Node Attribute 'x'", rotation=270, labelpad=15)
        # 余白調整
        plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
        plt.savefig(f"{title}.png")
        plt.close()

    def visualize_allchanel_graph(self,data,coordinate):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        for i in range(32):
            node_colors = [attrs['x'][i] for _, attrs in G.nodes(data=True)]
            sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            #print(G._node)
            plt.figure(figsize=(15, 15))
            nx.draw_networkx(
                G,
                pos = coordinate,
                with_labels=False,
                node_color=node_colors,
                cmap=plt.cm.rainbow,
                node_size=23,
                font_size=10
            )
            sm.set_array([])
            cbar = plt.colorbar(sm)
            # 余白調整
            plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            plt.savefig(f"./img/11_{i}.png")
            plt.close()
        

    def check_x(self,x):
        mean = torch.mean(x,dim=0)
        #print(f"列ごとの分散 : {mean}")
        variance = torch.var(x,dim=0,unbiased=False)
        #print(f"列ごとの分散 : {variance}")
        with open("check_x.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            writer.writerow(mean.detach().cpu().numpy())
            writer.writerow(variance.detach().cpu().numpy())
    

class MeshNetwork_visualize(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(505, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, data, coordinate):
        batch = data.batch
        #self.visualize_graph(data,coordinate,3,"0")

        data.x = F.relu(self.conv1(data.x, data.edge_index))
        self.visualize_allchanel_graph(data,coordinate)
        #self.visualize_graph(data,coordinate,3,"1")
        data.x = F.relu(self.conv2(data.x, data.edge_index))
        data.x = F.relu(self.conv3(data.x, data.edge_index))
        data.x = F.relu(self.conv4(data.x, data.edge_index))
        data.x = F.relu(self.conv5(data.x, data.edge_index))
        data.x = F.relu(self.conv6(data.x, data.edge_index))
        data.x = F.relu(self.conv7(data.x, data.edge_index))
        #self.visualize_graph(data,coordinate,3,"7")
        data.x = F.relu(self.conv8(data.x, data.edge_index))
        data.x = F.relu(self.conv9(data.x, data.edge_index))
        #self.visualize_graph(data,coordinate,3,"9")
        data.x = F.relu(self.conv10(data.x, data.edge_index))
        data.x = F.relu(self.conv11(data.x, data.edge_index))
        #self.check_x(data.x)
        #self.visualize_graph(data,coordinate,3,"11")
        #self.visualize_graph(data,coordinate,10,"11_10")
        #self.visualize_graph(data,coordinate,53,"11_53")
        #self.visualize_allchanel_graph(data,coordinate)
        #self.visualize_graph(data,coordinate,124,"11_124")
        y = global_mean_pool(data.x,batch)
        y = self.fc1(y)  
        y = self.fc2(y)
        return y
    
    def visualize_graph(self,data,coordinate,ch,title):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        node_colors = [attrs['x'][ch] for _, attrs in G.nodes(data=True)]
        sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
        #print(G._node)
        plt.figure(figsize=(15, 15))
        nx.draw_networkx(
            G,
            pos = coordinate,
            with_labels=False,
            node_color=node_colors,
            cmap=plt.cm.rainbow,
            node_size=23,
            font_size=10
        )
        sm.set_array([])
        cbar = plt.colorbar(sm)
        cbar.set_label("Node Attribute 'x'", rotation=270, labelpad=15)
        # 余白調整
        plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
        plt.savefig(f"{title}.png")
        plt.close()

    def visualize_allchanel_graph(self,data,coordinate):
        G = to_networkx(data, node_attrs='x' ,to_undirected=True)
        #print(list(G))
        # node_colors = data.y.numpy() if hasattr(data, 'y') else None
        for i in range(505):
            node_colors = [attrs['x'][i] for _, attrs in G.nodes(data=True)]
            sm = plt.cm.ScalarMappable(cmap=plt.cm.rainbow, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            #print(G._node)
            plt.figure(figsize=(15, 15))
            nx.draw_networkx(
                G,
                pos = coordinate,
                with_labels=False,
                node_color=node_colors,
                cmap=plt.cm.rainbow,
                node_size=23,
                font_size=10
            )
            sm.set_array([])
            # 余白調整
            plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            plt.savefig(f"./img/11_{i}.png")
            plt.close()
        

    def check_x(self,x):
        mean = torch.mean(x,dim=0)
        #print(f"列ごとの分散 : {mean}")
        variance = torch.var(x,dim=0,unbiased=False)
        #print(f"列ごとの分散 : {variance}")
        with open("check_x.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            writer.writerow(mean.detach().cpu().numpy())
            writer.writerow(variance.detach().cpu().numpy())

        


class MeshNetwork_alternative_input(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(505, 128)
        self.fc2 = torch.nn.Linear(128,1)  

    def forward(self, x,edge_index,batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)  
        x = self.fc2(x)
        return x

class MeshNetwork_excludeGMP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(3766 * 505, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, data):
        edge_index = data.edge_index
        x          = data.x
        ptr        = data.ptr

        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y

class MeshNetwork_excludeGMP_alternative_input(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,505)
    
        self.fc1 = torch.nn.Linear(3766 * 505, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, x,edge_index,batch,ptr):
        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y

class MeshNetwork_excludeGMP_11_10_alternative_input(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,10)
    
        self.fc1 = torch.nn.Linear(3766 * 10, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, x,edge_index,batch,ptr):
        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y

class MeshNetwork_excludeGMP_11_10(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,10)
    
        self.fc1 = torch.nn.Linear(3766 * 10, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, data):
        edge_index = data.edge_index
        x          = data.x
        ptr        = data.ptr
        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y
    
class MeshNetwork_11_10_alternative_input(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,10)
    
        self.fc1 = torch.nn.Linear(10, 10)
        self.fc2 = torch.nn.Linear(10,1)  

    def forward(self, x,edge_index,batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)
        x = self.fc2(x)
        return x
    
class MeshNetwork_11_10(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,10)
    
        self.fc1 = torch.nn.Linear(10, 10)
        self.fc2 = torch.nn.Linear(10,1)  

    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)
        x = self.fc2(x)
        return x
    
class MeshNetwork_excludeGMP_11_50_alternative_input(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,50)
    
        self.fc1 = torch.nn.Linear(3766 * 50, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, x,edge_index,batch,ptr):
        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y
    
class MeshNetwork_excludeGMP_11_50(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,50)
    
        self.fc1 = torch.nn.Linear(3766 * 50, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        ptr        = data.ptr
        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y

class MeshNetwork_11_50(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,50)
    
        self.fc1 = torch.nn.Linear(50, 50)
        self.fc2 = torch.nn.Linear(50,1)  

    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)
        x = self.fc2(x)
        return x
    
class MeshNetwork_excludeGMP_11_100(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,100)
    
        self.fc1 = torch.nn.Linear(3766 * 100, 1024)
        self.fc2 = torch.nn.Linear(1024,1)  

    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        ptr        = data.ptr
        batch_size = ptr.size(0) - 1
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        y = x.view(batch_size,-1)
        y = self.dropout(y)
        y = self.fc1(y)
        y = self.dropout(y)  
        y = self.fc2(y)
        return y

class MeshNetwork_11_100(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

        self.conv1 = GCNConv(7, 107)
        self.conv2 = GCNConv(107,274)
        self.conv3 = GCNConv(274,184)
        self.conv4 = GCNConv(184,70)
        self.conv5 = GCNConv(70,253)
        self.conv6 = GCNConv(253,167)
        self.conv7 = GCNConv(167,115)
        self.conv8 = GCNConv(115,167)
        self.conv9 = GCNConv(167,215)
        self.conv10 = GCNConv(215,147)
        self.conv11 = GCNConv(147,100)
    
        self.fc1 = torch.nn.Linear(100, 100)
        self.fc2 = torch.nn.Linear(100,1)  

    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        batch      = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        x = F.relu(self.conv5(x, edge_index))
        x = F.relu(self.conv6(x, edge_index))
        x = F.relu(self.conv7(x, edge_index))
        x = F.relu(self.conv8(x, edge_index))
        x = F.relu(self.conv9(x, edge_index))
        x = F.relu(self.conv10(x, edge_index))
        x = F.relu(self.conv11(x, edge_index))
        x = global_mean_pool(x,batch)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

#モデル辞書
MODEL_DICT = {
    "APredictorNet":APredictorNet,
    "GCNModel":GCNModel,
    "GCNModel_visualize":GCNModel_visualize,
    "GCNModel_LeakyReLU":GCNModel_LeakyReLU,
    "GCNModel_LeakyReLU_bn":GCNModel_LeakyReLU_bn,
    "GCNModel_LeakyReLU_bn_MaxPool":GCNModel_LeakyReLU_bn_MaxPool,
    "GCNModel_LeakyReLU_visualize":GCNModel_LeakyReLU_visualize,
    "GCNModel_LeakyReLU_bn_visualize":GCNModel_LeakyReLU_bn_visualize,
    "GCNModel_Tanh_bn_MaxPool":GCNModel_Tanh_bn_MaxPool,
    "GCNModel_LeakyReLU_bn_SAGPool":GCNModel_LeakyReLU_bn_SAGPool,
    "MeshNetwork":MeshNetwork,
    "MeshNetwork_v1":MeshNetwork_v1,
    "MeshNetwork_v1_visualize":MeshNetwork_v1_visualize,
    "MeshNetwork_v2":MeshNetwork_v2,
    "MeshNetwork_v2_visualize":MeshNetwork_v2_visualize,
    "MeshNetwork_visualize":MeshNetwork_visualize,
    "MeshNetwork_alternative_input":MeshNetwork_alternative_input,
    "MeshNetwork_excludeGMP_alternative_input":MeshNetwork_excludeGMP_alternative_input,
    "MeshNetwork_excludeGMP":MeshNetwork_excludeGMP,
    "MeshNetwork_excludeGMP_11_10_alternative_input":MeshNetwork_excludeGMP_11_10_alternative_input,
    "MeshNetwork_excludeGMP_11_10":MeshNetwork_excludeGMP_11_10,
    "MeshNetwork_11_10_alternative_input":MeshNetwork_11_10_alternative_input,
    "MeshNetwork_11_10":MeshNetwork_11_10,
    "MeshNetwork_excludeGMP_11_50_alternative_input":MeshNetwork_excludeGMP_11_50_alternative_input,
    "MeshNetwork_excludeGMP_11_50":MeshNetwork_excludeGMP_11_50,
    "MeshNetwork_11_50":MeshNetwork_11_50,
    "MeshNetwork_excludeGMP_11_100":MeshNetwork_excludeGMP_11_100,
    "MeshNetwork_11_100":MeshNetwork_11_100
}