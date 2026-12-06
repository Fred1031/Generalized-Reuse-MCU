import os
import sys
sys.path.append("../")
sys.path.append("../../")
import time
import argparse
import logging
import torch
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import utils
from timeit import default_timer as timer
from imagenetLoad import ImageNetDownSample

parser = argparse.ArgumentParser("resnet")
parser.add_argument('--epochs', type=int, default=50, help='num of training epochs')
parser.add_argument('--batch_size', type=int, default=100, help='batch size')
parser.add_argument('--learning_rate', type=float, default=0.1, help='init learning rate')
parser.add_argument('--momentum', type=float, default=0.7, help='momentum')
parser.add_argument('--weight_decay', type=float, default=0.0001, help='weight decay')
parser.add_argument('--grad_clip', type=float, default=5, help='gradient clipping')
parser.add_argument('--hash_vector_path', type=str, default='None', help='path of hash vectors')
parser.add_argument('--save', type=str, default='./EXP/resnet', help='experiment name')
parser.add_argument('--gpu', type=int, default=0, help='gpu device id')
args = parser.parse_args()

debugging = False

if debugging == False:

    utils.create_exp_dir(args.save)
    args.save = '{}/DR_nn2d-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
    utils.create_exp_dir(args.save)

    log_format = '%(asctime)s %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
        format=log_format, datefmt='%m/%d %I:%M:%S %p')
    fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
    fh.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(fh)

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
    logging.info('Inference time (sec): {}'.format(timer() - start))
    logging.info('Accuracy of the network on the 10000 test images: {}'.format(correct / total))
    return correct / total

def main():
    if not torch.cuda.is_available():
        logging.info('no gpu device available')
        sys.exit(1)

    cudnn.benchmark = True
    cudnn.enabled=True

    logging.info('gpu device = %d' % args.gpu)
    logging.info("args = %s", args)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    trainset = ImageNetDownSample(root='./data/SmallImageNet_64x64', train=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=4)

    testset = ImageNetDownSample(root='./data/SmallImageNet_64x64', train=False, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    criterion = nn.CrossEntropyLoss()

    from mcunet.model_zoo import net_id_list, build_model
    print(net_id_list)  # the list of models in the model zoo

    evaluation = False
    if evaluation == True:
        model, image_size, description = build_model(net_id="mcunet-in3", pretrained=True)  # you can replace net_id with any other option from net_id_list
        net = model
        net = net.cuda(device=0)
        acc = test(net, testset, testloader)
        print(acc)
        exit(0)

    # pytorch fp32 model
    model, image_size, description = build_model(net_id="mcunet-in0", pretrained=False)  # you can replace net_id with any other option from net_id_list
    print(model)

    net = model
    net = net.cuda(device=0)

    max_acc = 0
    optimizer = optim.SGD(net.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, 30, gamma=0.1, last_epoch=-1)
    for epoch in range(args.epochs):
        running_loss = 0.0
        net.train()
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            optimizer.zero_grad()
            outputs = net(inputs.cuda()).cpu()
            loss = criterion(outputs, labels)
            loss.backward() 
            nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            l = loss.detach().item()
            running_loss += l
            optimizer.step()
            if i % 100 == 99:
                logging.info('[epoch=%d, batch=%5d] loss: %.3f', epoch, i + 1, running_loss / 100)
                running_loss = 0.0

        scheduler.step()
        net.eval()
        acc = test(net, testset, testloader)
        if acc > max_acc:
            max_acc = acc
            logging.info("Saving currently best model..")
            utils.save(net, os.path.join(args.save, 'res.pt'))

        if epoch == 49:
            logging.info("Saving model in the 50th epoch..")
            utils.save(net, os.path.join(args.save, 'res_50.pt'))
            test(net, testset, testloader)
    logging.info("Saving model..")
    utils.save(net, os.path.join(args.save, 'res_100.pt'))
    test(net, testset, testloader)
    logging.info('Finished Training')


if __name__ == '__main__':
    main()