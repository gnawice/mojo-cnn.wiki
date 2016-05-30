There are some exotic network architectures out there. Convolution layers alone are a brain twister to implement efficiently, so I'm a big fan of keeping it as simple as possible to keep the code base manageable. VGG networks seemed to be a nice find since you don't need a branching architecture and can get good accuracy by just repeating some 3x3 kernels and reducing the amount of max pooing. However, with the goal to use portable CPU based code, there are just too many convolution layers so this architecture is slow on a CPU.  

Looking at the accuracy obtained from Stochastic Pooling and Fractional Max Pooling also seemed like a fairly simple approach that could produce good accuracy. The mojo cnn implementation of Stochastic Pooling, called semi-stochastic-pooling, does indeed improve most results over max pooling and additionally the slow down is minimal. A win, but the accuracy improvements do not seem state of the art.  Fractional Max Pooling will shrink the size of the feature maps slower, and this also can help accuracy, but now we add the expense of requiring more layers.

The easiest way to make CPU approaches fast, is basically to ensure every calculation is important to solving the problem at hand.  It's not always about crunching numbers faster, but it is also about working smarter. For instance, when mojo cnn trains, it will often bypass records if the model already can classify them accurately.  This will of course save time since we don't need to propogate the deltas through the network to update the weights. Another way to ensure fast processing is to keep the networks as small as possible. This is particularly important for the the first set of feature maps. This is not always a bad thing, I've often found good performance with little effort using shallow and skinny networks since they are much easier to train allowing quicker tuning of hyper parameters.

This brings us to what seems like an under appreciated discovery by Ben Graham [DeepCNet](http://arxiv.org/pdf/1409.6070v1.pdf). Sure it is popular because of [kaggle results](https://www.kaggle.com/c/cifar-10/leaderboard), but AlexNet is really close to LeNet... and that was the rave. I guess the issue is that DeepCNet has only really been proven on what is now considered 'toy problems'. [ImageNet 2014](http://image-net.org/challenges/LSVRC/2014/results) was not a good showing for DeepCNet - likely due to the relatively shallow architecture used for the problem. In any case, reading about DeepCNet, there are some attractive things about it with respect to CPUs. First, we are pooling data which helps reduce computation. Second, we are using a lot of 2x2 convolutions. I often wondered why no one used 2x2 or 4x4 convolutions.  Sure they are not symmetric about a center pixel, but in terms of fitting into things like SSE registers, they are tidy. Third, these pooling and convolution layers 'line up' such that it lends itself to merging the layers and computation of the 2x2 element. Forth, the architecture is simple - no branching, looping back, etc... Any CNN package can handle DeepCNet. Lastly, DeepCNet seems to be accurate with little tuning.

Since it seems like a no-brainer, I decided to focus on DeepCNet for mojo cnn (and there still is not a highly optimized version in mojo).  Not surprisingly, the speed was just OK but I could validate that the accuracy was better than other approaches I tried so far. How to speed this up? A hard way is to code up a layer that performs the convolutions and the max pool together - and this is still in progress.  A much easier way is to just not perform calculations on the sparse/empty areas of the feature maps. Honestly, I don't fully buy into the sparsity arguments. For efficiency, I want everything to be dense and compact.  

Running DeepCNet the way the author recommends was the first thing I didn't do.  By this, I mean I didn't pad the inputs to some large size just so I could squeeze in more layers. That seems crazy. Instead I add padding to feature maps further down in the hidden layers. This could add some boundary related artifacts, but it is much much faster to process a 28x28 MNIST image than it is to process a 96x96 MNIST padded image with mostly all zeros (and yes, I thought about an optimized convolution layer that essentially did run length encoding).  

Next, since DeepCNet uses relu activations, there were several feature maps that were essentially empty. With this being the case, it is no wonder one would need a lot of feature maps at each layer. Using elu ([despite the debate that these aren't better than things like shifted or leaky relu](http://nbviewer.jupyter.org/github/MarkDaoust/notebooks/blob/master/2015-11/ELU/ELU.ipynb)) we can ensure these feature maps don't die off. In fact, this also seems to allow one to use fewer feature maps and get a similar result.  

The number of feature maps grows slowly in a DeepCNet. If you want 100 feature maps pointing to the final layer, this requires you either have a fairly deep network, or you start off with a lot of feature maps since each layer past the first layer is just layer_number times the number of maps on first layer.  If you start with 10 maps and have 5 layers, your last layer will have 50 maps. This rule seems to be arbitrary. In order to boost the numnber of feature maps in the last layer while keeping the first layers small, I alternatively have been doubling the feature map count on each layer with data like MNIST. So if I start with 10 maps, the 5th layer would have 160 maps. Now I have a fatter, shallower, more dense network.

Lastly, I've tried to replace the max pool with a stochastic pool, but could not get this to work better. It may be that this promotes sparsity more than the max pool does.. which is not what we want. I've also tried using MFM layers (similar to maxout networks) and did not find that to help, though I thought it would keep the network dense as you pool feature maps. I think you just loose too many maps.

So how does this modified DeepCNet (maybe we call this DenseCNet) work?  Pretty good. 99.75% (0.25% error) on MNIST dataset with only random 2 pixel shifts for augmentation.  It took 2 hours to get to that level on a relatively fast laptop using only CPU. This accuracy is not near the best reported, but it is better than that obtained with DeepCNet while being more shallow and also competitive with more complex NIN networks with batch normalization.  This used dropout similarly to the way used in the DeepCNet paper. 

The mojo cnn network description for MNIST using modified DeepCNet:
```
input 28 28 1 identity
convolution 3 40 1 elu
max_pool 2 2
concatenate 15 15
deepcnet 80 elu
dropout 0.500000
deepcnet 160 elu
dropout 0.500000
deepcnet 320 elu
dropout 0.500000
fully_connected 10 softmax
```

For CIFAR-10 with only shift and flip data augmentation, we get 87.55% (12.45% error).  With relu activations the same network gives 85.91% (14.09% error). For CIFAR the feature maps grow slowly as explained in the DeepCNet paper. I'll experiment with more shallow dense networks, but CPU time is the holdup.

The mojo cnn network description for CIFAR-10 using modified DeepCNet:
```
input 32 32 3 identity
convolution 3 50 1 elu
max_pool 2 2
deepcnet 100 elu
dropout 0.100000
deepcnet 150 elu
concatenate 7 7
dropout 0.200000
deepcnet 200 elu
dropout 0.300000
deepcnet 250 elu
dropout 0.400000
fully_connected 10 tanh
```


More details... updated draft soon.

