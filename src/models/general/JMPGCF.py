# -*- coding: UTF-8 -*-

import torch
import torch.nn as nn
import numpy as np
import scipy.sparse as sp
import os
import pickle

from models.BaseModel import GeneralModel
from models.BaseImpressionModel import ImpressionModel


class JMPGCFBase(object):
    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of embedding vectors.')
        parser.add_argument('--n_layers', type=int, default=3,
                            help='Number of graph convolution layers.')
        parser.add_argument('--n_fold', type=int, default=100,
                            help='Number of folds for adjacency matrix splitting.')
        parser.add_argument('--use_cache', type=int, default=1,
                            help='Whether to use cache for adjacency matrices.')
        return parser

    def _base_init(self, args, corpus):
        self.args = args
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.n_fold = args.n_fold
        self.use_popularity = args.use_popularity
        self.use_layer_selection = args.use_layer_selection
        self.use_separated_bpr = args.use_separated_bpr
        self.use_multistage_training = args.use_multistage_training
        self.use_cache = args.use_cache
        self.popularity_granularities = args.popularity_granularities if self.use_popularity else [0]

        if self.use_cache:
            self._precompute_norm_adjs(corpus)
        else:
            self.norm_adjs = self._build_popularity_aware_adj_optimized(corpus)

        if self.use_layer_selection:
            self.l_odd, self.l_even = self._layer_selection_optimized(corpus)
        else:
            self.l_odd, self.l_even = 3, 4

        self._base_define_params()
        self.apply(self.init_weights)

    def _precompute_norm_adjs(self, corpus):
        cache_dir = os.path.join('../jmpgcf_cache' + self.args.dataset)
        os.makedirs(cache_dir, exist_ok=True)

        cache_file = os.path.join(cache_dir,
                                  f'norm_adjs_{self.user_num}_{self.item_num}_{hash(str(self.popularity_granularities))}.pkl')

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    if (cached_data.get('version') == '1.0' and
                            cached_data.get('user_num') == self.user_num and
                            cached_data.get('item_num') == self.item_num):
                        self.norm_adjs = cached_data['norm_adjs']
                        print("Loaded precomputed adjacency matrices from cache")
                        return
            except Exception as e:
                print(f"Cache loading failed: {e}, recalculating...")

        print("Precomputing adjacency matrices...")
        self.norm_adjs = self._build_popularity_aware_adj_optimized(corpus)

        cache_data = {
            'version': '1.0',
            'norm_adjs': self.norm_adjs,
            'user_num': self.user_num,
            'item_num': self.item_num,
            'popularity_granularities': self.popularity_granularities
        }
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        print("Adjacency matrices cached successfully")

    def _build_popularity_aware_adj_optimized(self, corpus):
        R = sp.lil_matrix((self.user_num, self.item_num), dtype=np.float32)

        user_items = list(corpus.train_clicked_set.items())
        for user, items in user_items:
            for item in items:
                R[user, item] = 1.0

        R = R.tocsr()

        A = sp.lil_matrix((self.user_num + self.item_num,
                           self.user_num + self.item_num), dtype=np.float32)

        A[:self.user_num, self.user_num:] = R
        A[self.user_num:, :self.user_num] = R.T
        A = A.tocsr()

        I = sp.eye(self.user_num + self.item_num, dtype=np.float32, format='csr')
        degree = np.array(A.sum(axis=1)).flatten()
        D = sp.diags(degree, format='csr')

        norm_adjs = []
        c = 0.1

        for k in self.popularity_granularities:
            D_plus_I = D + I
            diag_data = D_plus_I.diagonal()
            diag_data[diag_data == 0] = 1e-10

            D_inv_sqrt = sp.diags(np.power(diag_data, -0.5))
            D_exponent = sp.diags(np.power(diag_data, -0.5 + k * c))

            norm_adj = D_inv_sqrt.dot(A + I).dot(D_exponent)
            norm_adjs.append(norm_adj.tocsr())

        return norm_adjs

    def _layer_selection_optimized(self, corpus):
        alpha = 0.5
        N_user = self.user_num
        N_item = self.item_num

        if N_user < 1000:
            l_odd, l_even = 2, 3
        elif N_user < 10000:
            l_odd, l_even = 3, 4
        else:
            l_odd, l_even = 4, 5

        return l_odd, l_even

    def _convert_sp_mat_to_sp_tensor_optimized(self, X):
        coo = X.tocoo()
        indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
        values = torch.FloatTensor(coo.data)
        shape = torch.Size(coo.shape)

        return torch.sparse_coo_tensor(indices, values, shape, device=self.device)

    def _create_jmpgcf_embedding_optimized(self, ego_embeddings, norm_adj, n_layers=5):
        all_embeddings = [ego_embeddings]
        current_emb = ego_embeddings

        sparse_norm_adj = self._convert_sp_mat_to_sp_tensor_optimized(norm_adj)

        for layer in range(1, n_layers + 1):
            current_emb = torch.sparse.mm(sparse_norm_adj, current_emb)
            all_embeddings.append(current_emb)

        return all_embeddings

    def _base_define_params(self):
        self.user_emb = nn.Embedding(self.user_num, self.emb_size)
        self.item_emb = nn.Embedding(self.item_num, self.emb_size)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, feed_dict):
        user_ids = feed_dict['user_id']
        item_ids = feed_dict['item_id']
        ego_embeddings = torch.cat([self.user_emb.weight, self.item_emb.weight], 0)
        all_predictions = []

        if not self.use_popularity:
            norm_adjs_to_use = [self.norm_adjs[0]]
        else:
            norm_adjs_to_use = self.norm_adjs

        for k, norm_adj in enumerate(norm_adjs_to_use):
            all_embs = self._create_jmpgcf_embedding_optimized(ego_embeddings, norm_adj)

            if not self.use_layer_selection:
                selected_layers = [3, 4]
            else:
                selected_layers = []
                if self.l_odd < len(all_embs):
                    selected_layers.append(self.l_odd)
                if self.l_even < len(all_embs):
                    selected_layers.append(self.l_even)
                if not selected_layers:
                    selected_layers = [3, 4]

            k_predictions = []
            for layer_idx in selected_layers:
                layer_emb = all_embs[layer_idx]
                u_emb, i_emb = torch.split(layer_emb, [self.user_num, self.item_num])
                u_emb_selected = u_emb[user_ids]
                i_emb_selected = i_emb[item_ids]
                if len(i_emb_selected.shape) == 3:
                    u_expanded = u_emb_selected.unsqueeze(1)
                    layer_pred = torch.matmul(u_expanded, i_emb_selected.transpose(1, 2)).squeeze(1)
                else:
                    layer_pred = (u_emb_selected * i_emb_selected).sum(dim=-1)
                k_predictions.append(layer_pred)

            if k_predictions:
                k_final = sum(k_predictions) / len(k_predictions)
                all_predictions.append(k_final)

        if all_predictions:
            out_dict = {'prediction': sum(all_predictions), 'granular_predictions': all_predictions}
        else:
            u_emb = self.user_emb(user_ids)
            i_emb = self.item_emb(item_ids)
            out_dict = {'prediction': (u_emb.unsqueeze(1) * i_emb).sum(dim=-1), 'granular_predictions': []}

        return out_dict

class JMPGCF(GeneralModel, JMPGCFBase):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'batch_size',
                      'use_popularity', 'use_layer_selection',
                     'use_separated_bpr', 'use_multistage_training']

    @staticmethod
    def parse_model_args(parser):
        parser = JMPGCFBase.parse_model_args(parser)
        parser.add_argument('--use_popularity', type=int, default=1,
                            help='Whether to use multigrained popularity features.')
        parser.add_argument('--use_layer_selection', type=int, default=1,
                            help='Whether to use layer selection mechanism.')
        parser.add_argument('--use_separated_bpr', type=int, default=1,
                            help='Whether to use separated BPR loss.')
        parser.add_argument('--use_multistage_training', type=int, default=1,
                            help='Whether to use multistage stacked training.')
        parser.add_argument('--popularity_granularities', type=int, nargs='+',
                            default=[0, 1, 2],
                            help='List of k values for popularity granularities.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        if hasattr(args, 'popularity_granularities'):
            if isinstance(args.popularity_granularities, list):
                if args.popularity_granularities and isinstance(args.popularity_granularities[0], str):
                    args.popularity_granularities = [int(k) for k in args.popularity_granularities]
        self._base_init(args, corpus)
        self.current_stage = 0

    def set_training_stage(self, stage):
        self.current_stage = stage

    def forward(self, feed_dict):
        out_dict = JMPGCFBase.forward(self, feed_dict)
        return out_dict

    def separated_bpr_loss(self, out_dict, stage=0):
        if not self.use_separated_bpr:
            return super().loss(out_dict)

        granular_predictions = out_dict.get('granular_predictions', [])
        if len(granular_predictions) == 0:
            return super().loss(out_dict)

        active_granularities = granular_predictions[:stage + 1]
        total_loss = 0.0
        for pred in active_granularities:
            pos_pred = pred[:, 0]
            neg_pred = pred[:, 1:]
            neg_softmax = torch.softmax(neg_pred - neg_pred.max(dim=1, keepdim=True).values, dim=1)
            diff = pos_pred.unsqueeze(1) - neg_pred
            bpr_loss_per_neg = -torch.log(torch.sigmoid(diff) + 1e-8)

            weighted_loss = bpr_loss_per_neg * neg_softmax
            loss_per_sample = weighted_loss.sum(dim=1)
            total_loss += loss_per_sample.mean()

        return total_loss

    def l2_regularization(self, out_dict):
        l2_loss = 0.0
        for param in self.parameters():
            if param.requires_grad:
                l2_loss += torch.norm(param, p=2)
        return self.l2 * l2_loss