import numpy as np
import argparse
import math
import torch
from models import cls_model, DGCNN
from utils import create_dir, viz_seg

def create_parser():
    """Creates a parser for command-line arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument('--num_cls_class', type=int, default=3, help='The number of classes')
    parser.add_argument('--num_points', type=int, default=10000, help='The number of points per object to be included in the input data')

    # Directories and checkpoint/sample iterations
    parser.add_argument('--load_checkpoint', type=str, default='model_epoch_0')
    parser.add_argument('--i', type=int, default=0, help="index of the object to visualize")

    parser.add_argument('--test_data', type=str, default='./data/cls/data_test.npy')
    parser.add_argument('--test_label', type=str, default='./data/cls/label_test.npy')
    parser.add_argument('--output_dir', type=str, default='./output')

    parser.add_argument('--exp_name', type=str, default="exp", help='The name of the experiment')

    parser.add_argument('--ques', type=str, default="q1")
    parser.add_argument('--axis', type=str, default="")
    parser.add_argument('--deg', type=int, default=0)
    parser.add_argument('--model', type=str, default="")
    return parser


if __name__ == '__main__':
    parser = create_parser()
    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')

    create_dir(args.output_dir)

    # ------ TO DO: Initialize Model for Classification Task ------
    if args.model == "DGCNN":
        model = DGCNN(args).to(args.device)
        model_path = './checkpoints/cls_dgcnn/{}.pt'.format(args.load_checkpoint)
        print("## DGCNN Model loaded")
    else:
        model = cls_model().to(args.device)
        # Load Model Checkpoint
        model_path = './checkpoints/cls/{}.pt'.format(args.load_checkpoint)
        print("### model loaded")
    # Load Model Checkpoint
    # model_path = './checkpoints/cls/{}.pt'.format(args.load_checkpoint)
    with open(model_path, 'rb') as f:
        state_dict = torch.load(f, map_location=args.device)
        model.load_state_dict(state_dict)
    model.eval()
    print ("successfully loaded checkpoint from {}".format(model_path))


    # Sample Points per Object
    ind = np.random.choice(10000,args.num_points, replace=False)
    
    test_data = torch.from_numpy((np.load(args.test_data))[:,ind,:]).to(args.device)
    test_label = torch.from_numpy(np.load(args.test_label)).to(args.device)

    # ------ TO DO: Make Prediction ------
    if args.ques == "q1":
        print("#### Running Q1")
        pred_label = model.forward(test_data)
        pred_label = pred_label.max(dim=1)[1] # takeout indices

        # Compute Accuracy
        test_accuracy = pred_label.eq(test_label.data).cpu().sum().item() / (test_label.size()[0])
        print ("test accuracy: {}".format(test_accuracy))

        pred_label = pred_label.cpu()
        test_label = test_label.cpu()
    
        ### Q1 
        # Correct class
        for i in range(args.num_cls_class):
            idx = np.where((pred_label == test_label) * (pred_label == i))[0][0]
            viz_seg(test_data[idx].cpu(), torch.ones(len(test_data[idx])), "{}/cls_correct_{}_{}_{}.gif".format(args.output_dir, args.exp_name, pred_label[idx], int(test_label[idx])), args.device)

        # Incorrect class
        for i in range(args.num_cls_class):
            idx = np.where((pred_label != test_label) * (test_label == i))[0][0]
            viz_seg(test_data[idx].cpu(), torch.ones(len(test_data[idx])), "{}/cls_incorrect_{}_{}_{}.gif".format(args.output_dir, args.exp_name, pred_label[idx], int(test_label[idx])), args.device)

    ### Q3
    if args.ques == "q3_pts":
        pred_label = model.forward(test_data)
        pred_label = pred_label.max(dim=1)[1] # takeout indices

        # Compute Accuracy
        test_accuracy = pred_label.eq(test_label.data).cpu().sum().item() / (test_label.size()[0])
        print (f"num_points:{args.num_points} | test accuracy: {test_accuracy}")

        pred_label = pred_label.cpu()
        test_label = test_label.cpu()
    
        # Correct class
        for i in range(args.num_cls_class):
            idx = np.where((pred_label == test_label) * (pred_label == i))[0][0]
            viz_seg(test_data[idx].cpu(), torch.ones(len(test_data[idx])), "{}/cls_correct_{}_{}_{}_pts{}.gif".format(args.output_dir, args.exp_name, pred_label[idx], int(test_label[idx]), args.num_points), args.device)

        # Incorrect class
        for i in range(args.num_cls_class):
            idx = np.where((pred_label != test_label) * (test_label == i))[0][0]
            viz_seg(test_data[idx].cpu(), torch.ones(len(test_data[idx])), "{}/cls_incorrect_{}_{}_{}_pts{}.gif".format(args.output_dir, args.exp_name, pred_label[idx], int(test_label[idx]), args.num_points), args.device)

    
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
        pred_label = pred_label.max(dim=1)[1] # takeout indices

        # Compute Accuracy
        test_accuracy = pred_label.eq(test_label.data).cpu().sum().item() / (test_label.size()[0])
        print (f"axis :{args.axis}, deg :{args.deg} | test accuracy: {test_accuracy}")

        pred_label = pred_label.cpu()
        test_label = test_label.cpu()
    
        # Correct class
        for i in range(args.num_cls_class):
            idx = np.where((pred_label == test_label) * (pred_label == i))[0][0]
            viz_seg(test_data[idx].cpu(), torch.ones(len(test_data[idx])), "{}/cls_correct_{}_{}_{}_axis{}_deg{}.gif".format(args.output_dir, args.exp_name, pred_label[idx], int(test_label[idx]), args.axis, args.deg), args.device)

        # Incorrect class
        for i in range(args.num_cls_class):
            idx = np.where((pred_label != test_label) * (test_label == i))[0][0]
            viz_seg(test_data[idx].cpu(), torch.ones(len(test_data[idx])), "{}/cls_incorrect_{}_{}_{}_axis{}_deg{}.gif".format(args.output_dir, args.exp_name, pred_label[idx], int(test_label[idx]), args.axis, args.deg), args.device)





    
