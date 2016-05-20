The heart of mojo cnn is the network class. This is the primary interface to handle network construction, saving, reading, training, and prediction.

To construct a new network for training, you must call the mojo::network constructor and pass in the name of the optimization approach used. See solver.h for available optimization algorithms. ```"adam"``` and ```adagrad``` have been pretty reliable in my experience thought vanilla ```sgd``` seems to be what most use for deeper networks. Feel free to modify the code in solver.h to adjust parameters as needed.  One word of caution, the learning rate has been scaled such that the default of 0.01 is considered a good initial value for all solvers.

After the network is constructed, some initial items should be set such as enabling multi-threading, setting mini batch size, enabling smart training, and setting the initial learning rate. 

Next a network configuration will need to be constructed or loaded.  To manually construct a network, layer names and definitions are pushed-back onto a list of layers. All layers will be processed in the order they are pushed onto the list.  Next, layers must be connected. One can simply call ```connect_all()``` to sequentially connect all the layers in the ordered list, or each layer can be explicitly connected with the ```connect()``` call by passing the name of the pairs of layers.  If you read the code, the top layers are the first layers in the network (opposite to common convention). The first layer should be the name in the first argument (first in terms of data flow on forward pass). This individual connect call allows branching or will allow multiple inputs such as an image plus meta data. 

After the network is constructed and connected, training can begin. Training involves passing data and sometimes labels, into various train_xxx() functions.  This training is sandwiched between ```start_epoch()``` and ```end_epoch()``` calls. The ```start_epoch()``` function takes the cost (or loss) function as a parameter. Currently supported are ```"mse"``` and ```"cross_entropy"```.  

If your data is in a ```std::vector<std::vector<float>>``` and your labels are in ```std::vector<int>``` the code would look like this:

```
cnn.start_epoch("cross_entropy");

for (int k = 0; k<train_samples; k++)
  cnn.train_class(train_images[k].data(), train_labels[k]);

cnn.end_epoch();

```
The fact that you are coding the loop over the training data allows you to perform real-time data augmentation and insert other checks and logging as needed.

You can train for as many epochs as you'd like, or if smart training is enabled, you can loop until ```elvis_left_the_building()``` returns true.

When training is complete, you can save your model in text or binary format with ```write(filename)```.




