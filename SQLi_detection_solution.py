# -*- coding: utf-8 -*-
"""
Created on Sun Dec 23 01:17:03 2018

@author: TONMOY GHOSH
"""

#import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("D:/SQLi dl/SQLVD/corr_74_for_Chi2.csv")
dataset=data.dropna(how='any', axis=0)


#Making difference between train and test set
x = dataset.iloc[:, 0:12].values
y = dataset.iloc[:, 12].values

#Making test set
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.1, random_state = 0)
x_train = x_train.astype(float)
x_test = x_test.astype(float)

#Feature scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)


from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Dropout

#Initializing the NN
classifier = Sequential()
#Adding input & first hidden layers to the NN.
classifier.add(Dense(7, kernel_initializer = 'uniform', activation = 'relu', input_dim = 12))
classifier.add(Dropout(rate = 0.2))
classifier.add(Dense(1, kernel_initializer = 'uniform', activation = 'sigmoid'))

classifier.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])

history = classifier.fit(x_train, y_train, batch_size = 10, epochs = 500)

y_pred = classifier.predict_classes(x_test)

import sklearn.metrics as metrics
#from sklearn.metrics import confusion_matrix
cm = metrics.confusion_matrix(y_test, y_pred)

score = classifier.evaluate(x_train, y_train)

print("\nTest score:", score[0])
print('Test accuracy:', score[1])

print("\n%s: %.2f%%" % (classifier.metrics_names[1], score[1]*100))

print(history.history.keys())

preds = y_pred[:,0]
fpr, tpr, threshold = metrics.roc_curve(y_test, preds)
roc_auc = metrics.auc(fpr, tpr)


plt.plot(history.history['accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='lower right')
plt.savefig('Accu3.svg', format='svg', bbox_inches='tight', dpi=1200)
plt.show()


plt.plot(history.history['loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper right')
plt.savefig('Accu4.svg', format='svg', bbox_inches='tight', dpi=1200)
plt.show()

plt.title('Receiver Operating Characteristic')
plt.plot(fpr, tpr, 'b', label = 'AUC = %0.2f' % roc_auc)
plt.legend(loc = 'lower right')
plt.plot([0, 1], [0, 1],'r--')
plt.xlim([0, 1])
plt.ylim([0, 1])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show()






