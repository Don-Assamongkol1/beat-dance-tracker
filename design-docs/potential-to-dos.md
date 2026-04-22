- [] Maybe we can do embeddings on everyone we see in the video. This way if a background person matches better with an embedding of a background person, then our dancer is not assigned to that background person. Pigeon hole principle. 

- [] Better tracking: instead of bounding as a box to grab clothing similarity, can crop it better? After all most humans are not shaped like a box. Does this matter?....

- [] Extend calibration window / Use IoU throughout the video and not just during the beginning? I feel that if you have a lot of people who are standing still in the background, then box overlap is going to be huge b/c background people are basically static, and the dancers will be the only ones moving. 
  - I also suppose that you need to get the image embedding of the people before they do a cross over. 

- [] Literally get better embeddings by making sure the first five seconds of the video have the dancers turn around too


- [] Code / Implementation improvement: name the variables of this process to make clear that we have layer 1 then layer 2 (if we want to stick with this current way of processing images. )

- [] Better tracking: if you are more confident in one dancer, then you can use them as an anchor. And you'd want the other dancer to be pretty close-by to them most of the time
  - Maybe we can annotate our video with a confidence score too of how much we think this dancer is the dancer. How to normalize this? How to think about this? 1 is sure, 0 is surely not. What is 50% How is this distributed? 

- [] Foot velocity feature <<<<<<<<<------------------ 100% bottlenecked on tracking. 

- [] Understand the embedding pipeline. How are we getting the embeddings for the people we care about and how can we make it more accurate? Manifestation of this failing is we match a lot on background people Whereas we should just match to none if the other dancer is occluded

- []How to solve the problem of streaming the video back? Will we be able to stream it back with the foot annotations as well? Streaming it back right now would solve the problem that right now we blow up browser memory. The main value add here would be we can test this out on a longer video so we get better predictions when it comes to audio beats. We'll also need to add a parameter so we can specify how many seconds we should do video analysis as opposed to just audio analysis.

