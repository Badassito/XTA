# Optional FFV1 range decoding

The normal streaming FFmpeg decoder remains the default. To trial concurrent
reads and decoding of verified FFV1 groups, set
`YOLO_TTA_FFV1_RANGE_DECODERS=2` for a TTA invocation. Values above one request
the alternate route; values zero or one keep the ordinary route. The runtime
caps readers at four and divides the existing FFmpeg thread budget among them.
It does not increase the total requested decoder-thread budget.

The trial accepts a restricted, single-video-track Matroska FFV1 layout. It
walks container headers, checks the selected packets and codec reset flags,
and splits only at independently decodable, cluster-aligned boundaries. Stock
FFmpeg reads the original compressed byte ranges using its local `file`,
`subfile` and `concat` protocols. A small private header is staged on task
scratch; compressed payloads are not copied into a second full input file.

This is a local-file range implementation, including files exposed through a
mounted filesystem. It is not an S3 client. Unsupported container features,
ambiguous filenames, unavailable FFmpeg protocols or insufficient decoder
budget select the normal decoder before any decoded destination bytes are
written. Header indexing still has an I/O cost, which can matter on a remote
filesystem.

Every decoder writes its own disjoint destination span. Readiness advances in
source order, and completed later spans cannot skip an unfinished earlier
decoder. Exact frame bytes, EOF, process status and source identity are checked.
The final frame remains unavailable until whole-volume verification succeeds.
If a launched decoder fails, its peers are stopped and joined and readiness
fails. The partially written destination is not retried with another producer.

Local example files passed independent-group and complete-volume byte checks.
Small warmed local timing trials were mixed; two readers showed a modest
improvement on one bounded sample. Full production latency, NFS/S3 throughput
and different storage systems remain unqualified, so the trial is explicit
rather than an automatic default. Logs report whether the alternate route was
selected and why the normal decoder was retained.
