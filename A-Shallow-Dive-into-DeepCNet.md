There are some exotic network architectures out there. Convolution layers alone are a brain twister to implement efficiently, so I'm a big fan of keeping it as simple as possible to keep the code base manageable. VGG networks seemed to be a nice find since you don't need a branching architecture and can get good accuracy by just repeating some 3x3 kernels and reducing the max pooing. However, with the goal to use portable CPU based code, there are just too many convolution layers so this architecture is slow for CPU.  

Looking at the accuracy obtained from Stochastic Pooling and Fractional Max Pooling also seemed like a fairly simple approach that could produce good accuracy. The mojo cnn implementation of Stochastic Pooling, called semi-stochastic-pooling, does indeed improve most results over max pooling and additionally the slow down is minimal. A win, but the accuracy improvements do not seem state of the art.  Fractional Max Pooling will shrink the feature maps slower, and this also can help accuracy, but now we add the expense of requiring more layers.

The easiest way to make CPU approaches fast, is basically to ensure every calculation is important to solving the problem at hand.  It's not always about working harder/faster, but it is also about working smarter. For instance, when mojo cnn trains, it will often bypass records if the model already can classify them accurately.  This will of course save time, since why waste time updating the model for something it already knows? Another way to ensure fast processing is to keep the networks as small as possible. This is particularly important for the the first set of feature maps. I've often found better performance in the short run with shallow and skinny networks since they are much easier to train allowing quicker tuning of hyper parameters.

This brings us to DeepCNet. Before I read about DeepCNet, I often wondered why no one used 2x2 or 4x4 convolutions.  Sure they are not symmetric about a center pixel, but in terms of fitting into things like SSE registers, they are tidy. Since these 2x2 kernels work well for DeepCNet, I decided to focus on these for mojo cnn (and there still is not a highly optimized version in mojo).  In terms of how data is laid out, these 2x2 kernels and 2x2 max pooling units are nice and simple. Implementation is easy as any CNN package can string these together.  Not surprisingly, the speed was just OK but the accuracy was better than other approaches so far. How to speed this up? A hard way is to code up a layer that performs the convolutions and the max pool together - and this is still in progress.  A much easier way is to just not perform calculations on the sparse/empty areas of the feature maps. Honestly, I just skimmed the paper and need to read it in depth, but I'm not buying the sparsity arguments. I want everything to be dense and compact.  

Running DeepCNet the way the author recommends was the first thing I didn't do.  By this, I mean I didn't pad the inputs up real large just so I could squeeze in more layers. That seems crazy. Instead I add padding to feature maps further down in the hidden layers. This could add some boundary related artifacts, but it is much much faster to process a 28x28 MNIST image than it is to process a 96x96 MNIST padded image with mostly all zeros (and yes, I thought about an optimized conv layer that essentially did run length encoding).  

Next, with the relu activation, it was clear there were several feature maps that were essentially empty. With this being the case, it is no wonder you need a lot of feature maps at each layer. Using elu (despite the debate that these aren't better than things like shifted or leaky relu) we can ensure these feature maps don't die off. In fact, I believe this also allows one to use fewer feature maps and get a similar result.  

The number of feature maps grows slowly in a DeepCNet. If you want 100 or so inputs to the final layer, this requires you either have a fairly deep network, or you start off with a lot of feature maps since each layer past the first layer is just layer_number times maps on first layer.  If you start with 10 maps and have 5 layers, your last layer will have 50 maps. To boost this up and keep the number of layers lower, I alternatively have been doubling the feature map count on each layer. So if I start with 10 maps, the 5th layer would have 160 maps. Now I have a fatter, more dense network.

Lastly, I've tried to replace the max pool with a stochastic pool, but could not get this to work better. It may be that this promotes sparsity more than the max pool does.. which is not what we want. I've also tried using MFM layers (like maxout networks) and did not find that to help, though I thought it would keep the network dense. I think you just loose too many maps.

So how does this modified DeepCNet (maybe we call this DenseCNet) work?  Pretty good. 99.75% (0.25%) error on MNIST dataset with only random 2 pixel shifts for augmentation.  It took 2 hours to get to that level on a relatively fast laptop using only CPU. This accuracy is not near the best reported, but it is better than that obtained with DeepCNet while being more shallow and also competitive with more complex NIN networks with batch normalization.  Oh, and I used dropout similarly to the way used in the DeepCNet paper. 

In mojo, the network description is:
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

More details... updated draft soon.

