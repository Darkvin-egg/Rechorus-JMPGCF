# -*- coding: UTF-8 -*-

import os
import gc
import torch
import torch.nn as nn
import logging
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict

from utils import utils
from models.BaseModel import BaseModel
from helpers.BaseRunner import BaseRunner


class JMPGCFRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        """
        添加JMPGCF特有的运行参数
        """
        parser = BaseRunner.parse_runner_args(parser)
        parser.add_argument('--training_stages', type=int, default=3,
                            help='Number of training stages for multistage training.')
        parser.add_argument('--stage_epochs', type=str, default='50,30,20',
                            help='Epochs for each training stage, separated by comma.')
        parser.add_argument('--pop_granularity', type=str, default='coarse,medium,fine',
                            help='Popularity granularity levels for separated BPR loss.')
        return parser

    def __init__(self, args):
        super().__init__(args)
        self.training_stages = args.training_stages
        self.stage_epochs = [int(x) for x in args.stage_epochs.split(',')]
        self.pop_granularity = [x.strip() for x in args.pop_granularity.split(',')]

        if len(self.stage_epochs) != self.training_stages:
            raise ValueError("stage_epochs length must match training_stages")

    def train(self, data_dict: Dict[str, BaseModel.Dataset]):
        model = data_dict['train'].model
        print("=== 强制重新初始化Embedding层 ===")
        for name, module in model.named_modules():
            if isinstance(module, nn.Embedding):
                print(f"重新初始化: {name}")
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                print(f"初始化后范围: [{module.weight.min().item():.6f}, {module.weight.max().item():.6f}]")

        main_metric_results, dev_results = list(), list()
        self._check_time(start=True)

        try:
            current_epoch = 0
            for stage in range(self.training_stages):
                logging.info(f"Starting training stage {stage + 1}/{self.training_stages}")

                model.set_training_stage(stage)
                actual_epochs_run = 0

                stage_epoch_count = self.stage_epochs[stage]

                for epoch_in_stage in range(stage_epoch_count):
                    epoch = current_epoch + epoch_in_stage
                    if epoch >= self.epoch:
                        break

                    # Fit
                    self._check_time()
                    gc.collect()
                    torch.cuda.empty_cache()
                    loss = self.fit(data_dict['train'], epoch=epoch + 1, stage=stage)

                    if np.isnan(loss):
                        logging.info(f"Loss is Nan. Stop training at epoch {epoch + 1}.")
                        break

                    training_time = self._check_time()

                    if len(model.check_list) > 0 and self.check_epoch > 0 and epoch % self.check_epoch == 0:
                        utils.check(model.check_list)

                    dev_result = self.evaluate(data_dict['dev'], [self.main_topk], self.metrics)
                    dev_results.append(dev_result)
                    main_metric_results.append(dev_result[self.main_metric])

                    logging_str = f'Stage {stage + 1} Epoch {epoch + 1:<5} loss={loss:<.4f} [{training_time:<3.1f} s] dev=({utils.format_metric(dev_result)})'

                    # Test
                    if self.test_epoch > 0 and epoch % self.test_epoch == 0:
                        test_result = self.evaluate(data_dict['test'], self.topk[:1], self.metrics)
                        logging_str += f' test=({utils.format_metric(test_result)})'

                    testing_time = self._check_time()
                    logging_str += f' [{testing_time:<.1f} s]'

                    # Save
                    if max(main_metric_results) == main_metric_results[-1]:
                        model.save_model()
                        logging_str += ' *'

                    logging.info(logging_str)
                    actual_epochs_run = epoch_in_stage + 1

                    if self.early_stop > 0 and self.eval_termination(main_metric_results):
                        logging.info(f"Early stop at epoch {epoch + 1} based on dev result.")
                        break

                current_epoch += actual_epochs_run
                if current_epoch >= self.epoch:
                    break

        except KeyboardInterrupt:
            logging.info("Early stop manually")
            exit_here = input("Exit completely without evaluation? (y/n) (default n):")
            if exit_here.lower().startswith('y'):
                logging.info(os.linesep + '-' * 45 + ' END: ' + utils.get_time() + ' ' + '-' * 45)
                exit(1)

        best_epoch = main_metric_results.index(max(main_metric_results))
        logging.info(os.linesep + "Best Iter(dev)={:>5}\t dev=({}) [{:<.1f} s] ".format(
            best_epoch + 1, utils.format_metric(dev_results[best_epoch]), self.time[1] - self.time[0]))
        model.load_model()

    def fit(self, dataset: BaseModel.Dataset, epoch=-1, stage=0) -> float:
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)

        dataset.actions_before_epoch()

        model.train()
        loss_lst = list()
        dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
                        collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)

        for batch in tqdm(dl, leave=False, desc=f'Stage {stage + 1} Epoch {epoch:<3}', ncols=100, mininterval=1):
            batch = utils.batch_to_gpu(batch, model.device)

            item_ids = batch['item_id']
            indices = torch.argsort(torch.rand(*item_ids.shape), dim=-1)
            batch['item_id'] = item_ids[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices]

            if hasattr(model, 'prepare_multigranular_data'):
                batch = model.prepare_multigranular_data(batch, stage)

            model.optimizer.zero_grad()
            out_dict = model(batch)

            prediction = out_dict['prediction']
            if len(prediction.shape) == 2:
                restored_prediction = torch.zeros(*prediction.shape).to(prediction.device)
                restored_prediction[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices] = prediction
                out_dict['prediction'] = restored_prediction

            if hasattr(model, 'separated_bpr_loss') and model.use_separated_bpr:
                loss = model.separated_bpr_loss(out_dict, stage)
            else:
                loss = model.loss(out_dict)

            loss.backward()
            model.optimizer.step()
            loss_lst.append(loss.detach().cpu().data.numpy())

        return np.mean(loss_lst).item()

    def evaluate(self, dataset: BaseModel.Dataset, topks: list, metrics: list) -> Dict[str, float]:
        predictions = self.predict(dataset)
        return self.evaluate_method(predictions, topks, metrics)

    def predict(self, dataset: BaseModel.Dataset, save_prediction: bool = False) -> np.ndarray:
        dataset.model.eval()
        predictions = list()
        dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False, num_workers=self.num_workers,
                        collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)

        for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):
            if hasattr(dataset.model, 'inference'):
                prediction = dataset.model.inference(utils.batch_to_gpu(batch, dataset.model.device))['prediction']
            else:
                prediction = dataset.model(utils.batch_to_gpu(batch, dataset.model.device))['prediction']
            predictions.extend(prediction.cpu().data.numpy())

        predictions = np.array(predictions)

        if dataset.model.test_all:
            rows, cols = list(), list()
            for i, u in enumerate(dataset.data['user_id']):
                clicked_items = list(dataset.corpus.train_clicked_set[u] | dataset.corpus.residual_clicked_set[u])
                idx = list(np.ones_like(clicked_items) * i)
                rows.extend(idx)
                cols.extend(clicked_items)
            predictions[rows, cols] = -np.inf

        return predictions