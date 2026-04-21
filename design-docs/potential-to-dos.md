- [] Foot velocity feature

- [] Understand the embedding pipeline. How are we getting the embeddings for the people we care about and how can we make it more accurate? Manifestation of this failing is we match a lot on background people Whereas we should just match to none if the other dancer is occluded

- []How to solve the problem of streaming the video back? Will we be able to stream it back with the foot annotations as well? Streaming it back right now would solve the problem that right now we blow up browser memory. The main value add here would be we can test this out on a longer video so we get better predictions when it comes to audio beats. We'll also need to add a parameter so we can specify how many seconds we should do video analysis as opposed to just audio analysis.

