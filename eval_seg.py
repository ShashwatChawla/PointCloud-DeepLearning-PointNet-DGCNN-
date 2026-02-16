import numpy as np
import argparse

import torch
import math
from models import seg_model
from data_loader import get_data_loader
from utils import create_dir, viz_seg


def create_parser():
    """Creates a parser for command-line arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument('--num_seg_class', type=int, default=6, help='The number of segmentation classes')
    parser.add_argument('--num_points', type=int, default=10000, help='The number of points per object to be included in the input data')

    # Directories and checkpoint/sample iterations
    parser.add_argument('--load_checkpoint', type=str, default='model_epoch_0')
    parser.add_argument('--i', type=int, default=0, help="index of the object to visualize")

    parser.add_argument('--test_data', type=str, default='./data/seg/data_test.npy')
    parser.add_argument('--test_label', type=str, default='./data/seg/label_test.npy')
    parser.add_argument('--output_dir', type=str, default='./output')

    parser.add_argument('--exp_name', type=str, default="exp", help='The name of the experiment')


    parser.add_argument('--ques', type=str, default="q1")
    parser.add_argument('--axis', type=str, default="")
    parser.add_argument('--deg', type=int, default=0)
    
    return parser


if __name__ == '__main__':
    parser = create_parser()
    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')

    create_dir(args.output_dir)

    # ------ TO DO: Initialize Model for Segmentation Task  ------
    model = seg_model().to(args.device)
    
    # Load Model Checkpoint
    model_path = './checkpoints/seg/{}.pt'.format(args.load_checkpoint)
    with open(model_path, 'rb') as f:
        state_dict = torch.load(f, map_location=args.device)
        model.load_state_dict(state_dict)
    model.eval()
    print ("successfully loaded checkpoint from {}".format(model_path))


    # Sample Points per Object
    ind = np.random.choice(10000,args.num_points, replace=False)
    test_data = torch.from_numpy((np.load(args.test_data))[:,ind,:]).to(args.device)
    test_label = torch.from_numpy((np.load(args.test_label))[:,ind]).to(args.device)

    # ------ TO DO: Make Prediction ------
    if args.ques == "q1":
        pred_label = model.forward(test_data)
        pred_label = pred_label.max(dim=-1)[1] #take indices

        test_accuracy = pred_label.eq(test_label.data).cpu().sum().item() / (test_label.reshape((-1,1)).size()[0])
        print ("test accuracy: {}".format(test_accuracy))
        

        ### Q2
        # generate confidence for test-cases
        confidence_ = pred_label.eq(test_label.data).sum(1).double()
        
        # Compare predictions to ground truth
        correct = pred_label.eq(test_label)
        per_acc = correct.sum(dim=1).float() / test_label.size(1)
        

        # Best 4
        topk_vals, topk_inds = torch.topk(confidence_, 4)
        topk_inds = topk_inds.cpu()
        for idx in topk_inds:
            viz_seg(test_data[idx], test_label[idx], "{}/best_gt_{}_acc{:.4f}.gif".format(args.output_dir, idx, per_acc[idx]), args.device)
            viz_seg(test_data[idx], pred_label[idx], "{}/best_pred_{}_acc{:.4f}.gif".format(args.output_dir, idx, per_acc[idx]), args.device)
        
        # Worst 4
        worst_vals, worst_inds = torch.topk(confidence_, 4, largest=False)
        for idx in worst_inds:
            viz_seg(test_data[idx], test_label[idx], "{}/worst_gt_{}_acc{:.4f}.gif".format(args.output_dir, idx, per_acc[idx]), args.device)
            viz_seg(test_data[idx], pred_label[idx], "{}/worst_pred_{}_acc{:.4f}.gif".format(args.output_dir, idx, per_acc[idx]), args.device)
    
    ### Q3
    if args.ques == "q3_pts":
        pred_label = model.forward(test_data)
        pred_label = pred_label.max(dim=-1)[1] #take indices

        test_accuracy = pred_label.eq(test_label.data).cpu().sum().item() / (test_label.reshape((-1,1)).size()[0])
        print (f"num_points :{args.num_points} | test accuracy: {test_accuracy}")
        
        # generate confidence for test-cases
        confidence_ = pred_label.eq(test_label.data).sum(1).double()
        
        # Compare predictions to ground truth
        correct = pred_label.eq(test_label)
        per_acc = correct.sum(dim=1).float() / test_label.size(1)
        

        # Best 4
        topk_vals, topk_inds = torch.topk(confidence_, 4)
        topk_inds = topk_inds.cpu()
        for idx in topk_inds:
            viz_seg(test_data[idx], test_label[idx], "{}/best_gt_{}_acc{:.4f}_pts{}.gif".format(args.output_dir, idx, per_acc[idx], args.num_points), args.device)
            viz_seg(test_data[idx], pred_label[idx], "{}/best_pred_{}_acc{:.4f}_pts{}.gif".format(args.output_dir, idx, per_acc[idx], args.num_points), args.device)
        
        # Worst 4
        worst_vals, worst_inds = torch.topk(confidence_, 4, largest=False)
        for idx in worst_inds:
            viz_seg(test_data[idx], test_label[idx], "{}/worst_gt_{}_acc{:.4f}_pts{}.gif".format(args.output_dir, idx, per_acc[idx], args.num_points), args.device)
            viz_seg(test_data[idx], pred_label[idx], "{}/worst_pred_{}_acc{:.4f}_pts{}.gif".format(args.output_dir, idx, per_acc[idx], args.num_points), args.device)
    
    if args.ques == "q3_rot":
        rad_r = math.radians(args.deg)
        
        if args.axis == "x":
            rot_R = torch.tensor([
                        [1, 0, 0],
                        [0, math.cos(rad_r), -math.sin(rad_r)],
                        [0, math.sin(rad_r), math.cos(rad_r)]], dtype=torch.float32, device=args.device)

        if args.axis == "y":
            rot_R = torch.tensor([
                        [math.cos(rad_r), 0, math.sin(rad_r)],
                        [0, 1, 0],
                        [-math.sin(rad_r),0, math.cos(rad_r)]], dtype=torch.float32, device=args.device)

        if args.axis == "z":
            rot_R = torch.tensor([
                        [math.cos(rad_r), -math.sin(rad_r), 0],
                        [math.sin(rad_r),  math.cos(rad_r), 0],
                        [0, 0, 1]], dtype=torch.float32, device=args.device)

        
        test_data = torch.matmul(test_data, rot_R.T)
        pred_label = model.forward(test_data)
        pred_label = pred_label.max(dim=-1)[1] #take indices


        test_accuracy = pred_label.eq(test_label.data).cpu().sum().item() / (test_label.reshape((-1,1)).size()[0])
        print (f"axis :{args.axis}, deg :{args.deg} | test accuracy: {test_accuracy}")

        # generate confidence for test-cases
        confidence_ = pred_label.eq(test_label.data).sum(1).double()
        
        # Compare predictions to ground truth
        correct = pred_label.eq(test_label)
        per_acc = correct.sum(dim=1).float() / test_label.size(1)
        

        # Best 4
        topk_vals, topk_inds = torch.topk(confidence_, 4)
        topk_inds = topk_inds.cpu()
        for idx in topk_inds:
            viz_seg(test_data[idx], test_label[idx], "{}/best_gt_{}_acc{:.4f}_axis{}_deg{}.gif".format(args.output_dir, idx, per_acc[idx], args.axis, args.deg), args.device)
            viz_seg(test_data[idx], pred_label[idx], "{}/best_pred_{}_acc{:.4f}_axis{}_deg{}.gif".format(args.output_dir, idx, per_acc[idx], args.axis, args.deg), args.device)
        
        # Worst 4
        worst_vals, worst_inds = torch.topk(confidence_, 4, largest=False)
        for idx in worst_inds:
            viz_seg(test_data[idx], test_label[idx], "{}/worst_gt_{}_acc{:.4f}_axis{}_deg{}.gif".format(args.output_dir, idx, per_acc[idx], args.axis, args.deg), args.device)
            viz_seg(test_data[idx], pred_label[idx], "{}/worst_pred_{}_acc{:.4f}_axis{}_deg{}.gif".format(args.output_dir, idx, per_acc[idx], args.axis, args.deg), args.device)
    