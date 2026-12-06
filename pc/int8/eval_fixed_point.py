
"""Generic training script that train a model using a given dataset."""

import sys
import torch
import argparse
import torchvision
from timeit import default_timer as timer
import torchvision.transforms as transforms


sys.path.append("../models")
sys.path.append("../../")
sys.path.append("../")
import utils

parser = argparse.ArgumentParser("Evaluating a model")
parser.add_argument('--model_path', type=str, default='../pre_trained_models/squeeze_complex_bypass.pt', help='model directory')
parser.add_argument('--dataset_path', type=str, default='../../data', help='dataset directory')
parser.add_argument('--model_name', type=str, default='SqueezeNet', help='name of model')
parser.add_argument('--batch_size', type=int, default=256, help='batch size')
parser.add_argument('--trec', type=str, default=[0]*26, 
                        action=utils.SplitArgs, help='indication of using trec on each conv layer')
parser.add_argument('--L', type=str, default=[1]*26, action=utils.SplitArgs, 
                        help='L of each conv layer')
parser.add_argument('--H', type=str, default=[1]*26, action=utils.SplitArgs, 
                        help='H of each conv layer')
parser.add_argument('--bp_trec', type=str, default=[0]*4, 
                        action=utils.SplitArgs, help='indication of using trec on each conv layer')
parser.add_argument('--bp_L', type=str, default=[1]*4, action=utils.SplitArgs, 
                        help='L of each conv layer')
parser.add_argument('--bp_H', type=str, default=[1]*4, action=utils.SplitArgs, 
                        help='H of each conv layer')
parser.add_argument('--gpu', type=int, default=0, help='gpu device id')
parser.add_argument('--layout', type=str, default=[0]*26, action=utils.SplitArgs,
                        help='data layout for reuse')
parser.add_argument('--bp_layout', type=str, default=[0]*4, action=utils.SplitArgs,
                        help='data layout for reuse')
parser.add_argument('--tiling_factor', type=str, default=[2]*2, action=utils.SplitArgs, 
                        help='tiling factor for reuse')
args = parser.parse_args()


# Load test data
def load_test_data(batch_size=100):
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    testset = torchvision.datasets.CIFAR10(root=args.dataset_path, train=False,
                                            download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, pin_memory=True,
                                            shuffle=False, num_workers=0)
    return testset, testloader


# Evaluation
def test(net, testset, testloader): 
    correct = 0
    total = 0
    start = timer()
    with torch.no_grad():
        for i, data in enumerate(testloader):
            images, labels = data
            images = images.cuda()
            outputs = net(images).cpu()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print('Inference time (sec): {}'.format(timer() - start))
    print('Accuracy of the network on the 10000 test images: {}'.format(correct / total))
    return correct / total

def main():
    if not torch.cuda.is_available():
        print('no gpu device available')
        sys.exit(1)
    torch.cuda.set_device(args.gpu)

    current_layer = 0

    if args.model_name == 'Squeeze_complex_bypass' :
        for i in range(26):
            if args.trec[i] == 1:
                current_layer = i
        print(f"squeeze_conv_{current_layer}_layout_{args.layout[current_layer]}_L_{args.L[current_layer]}")

    testset, testloader = load_test_data(args.batch_size)

    import pickle

    # INT8 experiment: replace the network by the pickled model below
    with open('cifar10_m4.pkl', 'rb') as f:
        model = pickle.load(f)

    net = utils.get_network(args)
    net.eval()
    net.load_state_dict(torch.load(args.model_path, map_location="cuda:0"))

    net = model
    net = net.cuda()
    accuracy = test(net, testset, testloader)

    from conv_layer import m_square_product_w_square
    from conv_layer import sum_nonzero_counts
    from conv_layer import total_vectors
    import statistics as stats
    if len(m_square_product_w_square) > 1:
        print(stats.mean(m_square_product_w_square), stats.variance(m_square_product_w_square))
    elif len(m_square_product_w_square) == 1:
        print(stats.mean(m_square_product_w_square))

    if len(m_square_product_w_square) >= 1:
        print(f"\n [L = {args.L[current_layer]}] ====> batch size / accuracy / rc ratio: ", args.L[current_layer], args.batch_size, accuracy, (total_vectors - sum_nonzero_counts) / total_vectors, args.layout[current_layer])
        print(stats.mean(m_square_product_w_square), stats.variance(m_square_product_w_square), (total_vectors - sum_nonzero_counts) / total_vectors, accuracy)
        print('')
    elif total_vectors > 0:
        print(f"\n [L = {args.L[current_layer]}] ====> batch size / accuracy / rc ratio: ", args.L[current_layer], args.batch_size, accuracy, (total_vectors - sum_nonzero_counts) / total_vectors, args.layout[current_layer])
    else:
        print(f"\n [L = {args.L[current_layer]}] ====> batch size / accuracy / rc ratio: ", args.L[current_layer], args.batch_size, accuracy, 0, args.layout[current_layer])


if __name__ == '__main__':
    main()

