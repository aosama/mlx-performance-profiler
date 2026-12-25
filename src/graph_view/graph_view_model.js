/*
 * mlx-performance-profiler graph view: the model.
 *
 * Turns a measurement document (schema version 1, docs/measurement-file.md)
 * into the nodes and edges the view draws. Pure: no DOM and no Cytoscape,
 * so the rules that decide what a reader sees (costs, stage edges, the hot
 * path) are unit-tested under Node (tests/graph_view/).
 *
 * Reading the same document the profiler writes to disk means the picture
 * and the data file cannot disagree.
 */
(function (globalRoot) {
  "use strict";

  var graphView = globalRoot.mlxPerfGraphView = globalRoot.mlxPerfGraphView || {};

  graphView.CLASSIFICATION_TO_LABEL = {
    compute: "compute",
    wait_on_other_stream: "stalled on another stream",
    gpu_scheduling: "GPU scheduling",
    wait_on_own_stream: "queued on its own stream",
    wait_on_host: "host issue"
  };
  // [document field, reader's name, report colour token], in the order the
  // timeline draws a node's slices.
  graphView.SLICE_FIELDS = [
    ["wait_on_host_us", "host issue", "--slice-cpu"],
    ["wait_on_own_stream_us", "queued", "--slice-queued"],
    ["wait_on_other_stream_us", "stalled", "--slice-stalled"],
    ["gpu_scheduling_us", "GPU scheduling", "--slice-scheduling"],
    ["compute_us", "compute", "--slice-compute"],
    ["result_latency_us", "result", "--slice-result"]
  ];
  // Long fused names ("CompiledExpBroadcastBroadcastAddAsType…") would make
  // boxes too wide to lay out; the full name is in the tooltip.
  var MAX_DISPLAYED_OP_NAME_LENGTH = 26;
  var MIN_COLLAPSED_SLICE_UPDATE_CHAIN = 4;

  graphView.formatMicroseconds = function (microseconds) {
    if (typeof microseconds !== "number" || isNaN(microseconds)) { return "n/a"; }
    if (Math.abs(microseconds) < 1000) { return microseconds.toFixed(1) + " µs"; }
    if (Math.abs(microseconds) < 1e6) { return (microseconds / 1000).toFixed(2) + " ms"; }
    return (microseconds / 1e6).toFixed(2) + " s";
  };

  graphView.formatBytes = function (byteCount) {
    var units = ["B", "KiB", "MiB", "GiB"];
    var scaled = typeof byteCount === "number" ? byteCount : 0;
    var unitIndex = 0;
    while (scaled >= 1024 && unitIndex < units.length - 1) { scaled /= 1024; unitIndex += 1; }
    return (unitIndex === 0 ? String(scaled) : scaled.toFixed(1)) + " " + units[unitIndex];
  };

  graphView.shortenOpName = function (opName) {
    return opName.length > MAX_DISPLAYED_OP_NAME_LENGTH
      ? opName.slice(0, MAX_DISPLAYED_OP_NAME_LENGTH - 1) + "…" : opName;
  };

  // A timed unit's cost is its GPU-measured compute. A stage-timed job's
  // nodes were not timed one by one, so their cost is the serial pass's
  // time for the node run alone, and the caption says so.
  graphView.describeNodeCost = function (nodeRecord) {
    if (typeof nodeRecord.compute_us === "number") {
      return { microseconds: nodeRecord.compute_us,
               prefix: nodeRecord.is_compute_gpu_measured ? "gpu " : "~" };
    }
    if (typeof nodeRecord.serial_duration_us === "number") {
      return { microseconds: nodeRecord.serial_duration_us, prefix: "alone " };
    }
    return { microseconds: 0, prefix: "" };
  };

  function lookupInternedString(stringTable, stringIndex) {
    return typeof stringIndex === "number" && stringIndex >= 0 && stringIndex < stringTable.length
      ? stringTable[stringIndex] : null;
  }

  function decodeSkeletonNode(tuple, detailIndex, stringTable) {
    var launchSummary = Array.isArray(tuple[12]) ? tuple[12] : null;
    var searchNameIds = launchSummary && Array.isArray(launchSummary[3]) ? launchSummary[3] : [];
    return {
      position: tuple[0],
      label: tuple[1] || "",
      op_name: lookupInternedString(stringTable, tuple[2]) || "",
      kernel_name: lookupInternedString(stringTable, tuple[3]),
      stream_index: tuple[4] || 0,
      output_bytes: tuple[5] || 0,
      input_positions: tuple[6] || [],
      cross_stream_input_positions: tuple[7] || [],
      classification: lookupInternedString(stringTable, tuple[8]),
      compute_us: tuple[9],
      is_compute_gpu_measured: tuple[10] === null || tuple[10] === undefined ? null : Boolean(tuple[10]),
      serial_duration_us: tuple[11],
      _launchSummary: launchSummary,
      _launchSearchNames: searchNameIds.map(function (nameId) {
        return lookupInternedString(stringTable, nameId) || "";
      }),
      _detailIndex: detailIndex,
      _detailsLoaded: false
    };
  }

  // Expands one node's heavy hover payload (shape, dtype, six-slice timing,
  // kernel launches) from the compact embedded store on first hover/click (#100).
  graphView.resolveNodeDetails = function (graphModel, position) {
    var nodeRecord = graphModel.positionToNode[position];
    if (!nodeRecord || nodeRecord._detailsLoaded || !graphModel._nodeDetailsStore) {
      return nodeRecord;
    }
    var detailTuple = graphModel._nodeDetailsStore[nodeRecord._detailIndex];
    nodeRecord._detailsLoaded = true;
    if (!Array.isArray(detailTuple)) { return nodeRecord; }
    var stringTable = graphModel._stringTable || [];
    nodeRecord.shape = detailTuple[0] || [];
    nodeRecord.dtype = lookupInternedString(stringTable, detailTuple[1]) || "";
    var slices = detailTuple[2];
    if (Array.isArray(slices) && slices.length >= 7) {
      nodeRecord.wall_us = slices[0];
      nodeRecord.wait_on_host_us = slices[1];
      nodeRecord.wait_on_own_stream_us = slices[2];
      nodeRecord.wait_on_other_stream_us = slices[3];
      nodeRecord.gpu_scheduling_us = slices[4];
      nodeRecord.compute_us = slices[5];
      nodeRecord.result_latency_us = slices[6];
    }
    var launches = detailTuple[3];
    nodeRecord.kernel_dispatches = Array.isArray(launches) ? launches.map(function (launchTuple) {
      return {
        kernel_function_name: lookupInternedString(stringTable, launchTuple[0]),
        threadgroup_count: launchTuple[1],
        threadgroup_thread_count: launchTuple[2]
      };
    }) : [];
    return nodeRecord;
  };

  graphView.buildGraphModel = function (measurementDocument) {
    var isEmbedded = measurementDocument && measurementDocument.format === "embedded_v1";
    var stringTable = isEmbedded ? (measurementDocument.strings || []) : null;
    var nodeRecords = isEmbedded
      ? (measurementDocument.nodes || []).map(function (tuple, detailIndex) {
          return decodeSkeletonNode(tuple, detailIndex, stringTable);
        })
      : (measurementDocument.nodes || []);
    var stageRecords = measurementDocument.stages || [];
    var positionToNode = {};
    var nodeToStage = {};
    nodeRecords.forEach(function (nodeRecord) { positionToNode[nodeRecord.position] = nodeRecord; });
    stageRecords.forEach(function (stageRecord) {
      stageRecord.node_positions.forEach(function (position) { nodeToStage[position] = stageRecord.stage_position; });
    });
    return {
      variantName: measurementDocument.variant_name || "variant",
      isStageTimed: measurementDocument.granularity === "per_stage" && stageRecords.length > 0,
      nodeRecords: nodeRecords,
      stageRecords: stageRecords,
      positionToNode: positionToNode,
      nodeToStage: nodeToStage,
      hoverPayloadsOmitted: Boolean(isEmbedded && measurementDocument.hover_payloads_omitted),
      expandedChainHeads: new Set(),
      collapsedPositionToRepresentative: {},
      positionToExpandedChainHead: {},
      _stringTable: stringTable,
      _nodeDetailsStore: isEmbedded && Array.isArray(measurementDocument.node_details)
        ? measurementDocument.node_details : null,
      // 0 when unknown: occupancy is then never claimed.
      gpuCoreCount: isEmbedded
        ? (measurementDocument.gpu_core_count || 0)
        : ((measurementDocument.job && measurementDocument.job.gpu &&
            measurementDocument.job.gpu.core_count) || 0)
    };
  };

  // A node's kernel launches as the view shows them, or null when it launched
  // none. A threadgroup runs on one GPU core, so the launch with the fewest
  // threadgroups bounds how many cores the node can keep busy.
  graphView.describeNodeLaunches = function (nodeRecord, gpuCoreCount) {
    var isCoreCountKnown = gpuCoreCount > 0;
    if (Array.isArray(nodeRecord._launchSummary)) {
      var launchCount = nodeRecord._launchSummary[0];
      var fewestFromSummary = nodeRecord._launchSummary[1];
      if (!launchCount) { return null; }
      return {
        launchCount: launchCount,
        fewestThreadgroups: fewestFromSummary,
        lowestCoverage: isCoreCountKnown ? Math.min(1, fewestFromSummary / gpuCoreCount) : -1,
        coresWithWork: isCoreCountKnown ? Math.min(fewestFromSummary, gpuCoreCount) : null,
        underfillingLaunchCount: isCoreCountKnown ? (nodeRecord._launchSummary[2] || 0) : 0
      };
    }
    var launches = nodeRecord.kernel_dispatches || [];
    if (launches.length === 0) { return null; }
    var fewestThreadgroups = Math.min.apply(null, launches.map(function (launch) { return launch.threadgroup_count; }));
    return {
      launchCount: launches.length,
      fewestThreadgroups: fewestThreadgroups,
      lowestCoverage: isCoreCountKnown ? Math.min(1, fewestThreadgroups / gpuCoreCount) : -1,
      coresWithWork: isCoreCountKnown ? Math.min(fewestThreadgroups, gpuCoreCount) : null,
      underfillingLaunchCount: isCoreCountKnown ? launches.filter(function (launch) {
        return launch.threadgroup_count < gpuCoreCount;
      }).length : 0
    };
  };

  function launchSearchText(nodeRecord) {
    if (Array.isArray(nodeRecord._launchSearchNames)) {
      return nodeRecord._launchSearchNames.join(" ");
    }
    return (nodeRecord.kernel_dispatches || []).map(function (launch) { return launch.kernel_function_name || ""; }).join(" ");
  }

  function nodeElement(nodeRecord, maximumCost, gpuCoreCount) {
    var cost = graphView.describeNodeCost(nodeRecord);
    var displayName = graphView.shortenOpName(nodeRecord.kernel_name || nodeRecord.op_name || nodeRecord.label);
    var launches = graphView.describeNodeLaunches(nodeRecord, gpuCoreCount);
    var cannotFillGpu = launches !== null && launches.underfillingLaunchCount > 0;
    return { group: "nodes", data: {
      id: "n" + nodeRecord.position, kind: "node", order: nodeRecord.position, position: nodeRecord.position,
      caption: displayName + "\n" + cost.prefix + graphView.formatMicroseconds(cost.microseconds) +
               " · " + graphView.formatBytes(nodeRecord.output_bytes) +
               (cannotFillGpu ? "\n⚠ " + launches.coresWithWork + " of " + gpuCoreCount + " cores" : ""),
      cost: cost.microseconds, costShare: maximumCost > 0 ? cost.microseconds / maximumCost : 0,
      classification: nodeRecord.classification, streamIndex: nodeRecord.stream_index,
      lowestCoverage: launches === null ? -1 : launches.lowestCoverage, cannotFillGpu: cannotFillGpu,
      searchText: [nodeRecord.op_name, nodeRecord.kernel_name, nodeRecord.label, launchSearchText(nodeRecord)]
        .join(" ").toLowerCase(),
      width: Math.max(104, Math.min(240, 7.2 * Math.max(displayName.length, 17))),
      height: cannotFillGpu ? 56 : 42
    } };
  }

  function maximumNodeCost(nodeRecords) {
    return nodeRecords.reduce(function (maximum, nodeRecord) {
      return Math.max(maximum, graphView.describeNodeCost(nodeRecord).microseconds);
    }, 0);
  }

  function isSliceUpdateRecord(nodeRecord) {
    return Boolean(nodeRecord && typeof nodeRecord.op_name === "string" &&
                   nodeRecord.op_name.indexOf("SliceUpdate") === 0);
  }

  // Finds linear single-consumer SliceUpdate chains of length k >= 4 among
  // `shownRecords`, plus dedicated single-consumer feeder Slice ops (#127).
  function detectSliceUpdateChains(shownRecords) {
    var byPos = {};
    var consumerCounts = {};
    var soleConsumers = {};
    shownRecords.forEach(function (rec) {
      byPos[rec.position] = rec;
      consumerCounts[rec.position] = 0;
    });
    shownRecords.forEach(function (rec) {
      new Set(rec.input_positions || []).forEach(function (producerPos) {
        if (!byPos[producerPos]) { return; }
        consumerCounts[producerPos] += 1;
        soleConsumers[producerPos] = rec.position;
      });
    });
    function previousUpdatePos(consumerRec) {
      if (!isSliceUpdateRecord(consumerRec)) { return -1; }
      var matched = -1;
      new Set(consumerRec.input_positions || []).forEach(function (inputPos) {
        var producer = byPos[inputPos];
        if (!isSliceUpdateRecord(producer) || producer.op_name !== consumerRec.op_name ||
            producer.output_bytes !== consumerRec.output_bytes ||
            producer.stream_index !== consumerRec.stream_index ||
            consumerCounts[inputPos] !== 1) { return; }
        matched = matched === -1 ? inputPos : -2;
      });
      return matched >= 0 ? matched : -1;
    }
    var chains = [];
    var claimedFeeders = new Set();
    shownRecords.forEach(function (rec) {
      if (!isSliceUpdateRecord(rec) || previousUpdatePos(rec) !== -1) { return; }
      var updates = [rec];
      for (var cur = rec; consumerCounts[cur.position] === 1; ) {
        var nextRec = byPos[soleConsumers[cur.position]];
        if (!nextRec || previousUpdatePos(nextRec) !== cur.position) { break; }
        updates.push(nextRec);
        cur = nextRec;
      }
      if (updates.length < MIN_COLLAPSED_SLICE_UPDATE_CHAIN) { return; }
      var feeders = [];
      updates.forEach(function (updateRec, index) {
        var prevPos = index > 0 ? updates[index - 1].position : -1;
        new Set(updateRec.input_positions || []).forEach(function (inputPos) {
          var feeder = byPos[inputPos];
          if (inputPos !== prevPos && feeder && feeder.op_name === "Slice" &&
              feeder.stream_index === rec.stream_index && consumerCounts[inputPos] === 1 &&
              !claimedFeeders.has(inputPos)) {
            claimedFeeders.add(inputPos);
            feeders.push(feeder);
          }
        });
      });
      chains.push({ headPosition: rec.position, tailRecord: updates[updates.length - 1],
                    updates: updates, feeders: feeders,
                    members: updates.concat(feeders).sort(function (a, b) { return a.position - b.position; }) });
    });
    return chains;
  }

  function collapsedChainElement(chain, maximumCost, gpuCoreCount) {
    var totalCost = 0;
    var totalMemberBytes = 0;
    var lowestCoverage = -1;
    var underfillingCount = 0;
    var costPrefix = "";
    var searchTokens = ["serialsliceupdatechain"];
    chain.members.forEach(function (member) {
      var memberCost = graphView.describeNodeCost(member);
      totalCost += memberCost.microseconds;
      if (!costPrefix && memberCost.prefix) { costPrefix = memberCost.prefix; }
      totalMemberBytes += member.output_bytes || 0;
      var launches = graphView.describeNodeLaunches(member, gpuCoreCount);
      if (launches) {
        underfillingCount += launches.underfillingLaunchCount;
        if (launches.lowestCoverage >= 0) {
          lowestCoverage = lowestCoverage < 0 ? launches.lowestCoverage
            : Math.min(lowestCoverage, launches.lowestCoverage);
        }
      }
      searchTokens.push(member.op_name || "", member.kernel_name || "", member.label || "", launchSearchText(member));
    });
    var displayName = "SerialSliceUpdateChain ×" + chain.updates.length;
    var cannotFillGpu = underfillingCount > 0;
    return { group: "nodes", data: {
      id: "n" + chain.headPosition, kind: "collapsed_chain",
      order: chain.tailRecord.position, position: chain.headPosition,
      chainHeadPosition: chain.headPosition, tailPosition: chain.tailRecord.position,
      sliceUpdateCount: chain.updates.length, feederSliceCount: chain.feeders.length,
      memberPositions: chain.members.map(function (member) { return member.position; }),
      destinationBytes: chain.tailRecord.output_bytes, totalMemberOutputBytes: totalMemberBytes,
      caption: displayName + "\n" + costPrefix + graphView.formatMicroseconds(totalCost) +
               " · " + graphView.formatBytes(chain.tailRecord.output_bytes) +
               (cannotFillGpu ? "\n⚠ " + underfillingCount + (underfillingCount === 1 ? " launch" : " launches") + " leave cores idle" : ""),
      cost: totalCost, costShare: maximumCost > 0 ? totalCost / maximumCost : 0,
      classification: chain.updates[0].classification, streamIndex: chain.updates[0].stream_index,
      lowestCoverage: lowestCoverage, cannotFillGpu: cannotFillGpu,
      searchText: searchTokens.join(" ").toLowerCase(),
      width: Math.max(196, Math.min(260, 7.4 * displayName.length)),
      height: cannotFillGpu ? 60 : 46
    } };
  }

  // Every primitive (or only `memberPositions`) and the producer → consumer
  // edges among them. Linear SliceUpdate chains of length k >= 4 collapse into
  // an expandable SerialSliceUpdateChain ×k super-node (#127).
  graphView.buildNodeElements = function (graphModel, memberPositions) {
    var memberSet = memberPositions ? new Set(memberPositions) : null;
    var shownRecords = graphModel.nodeRecords.filter(function (nodeRecord) {
      return !memberSet || memberSet.has(nodeRecord.position);
    });
    var expandedHeads = graphModel.expandedChainHeads || new Set();
    var collapsedToRep = {};
    var expandedToHead = {};
    var headToChain = {};
    detectSliceUpdateChains(shownRecords).forEach(function (chain) {
      if (expandedHeads.has(chain.headPosition)) {
        chain.members.forEach(function (member) { expandedToHead[member.position] = chain.headPosition; });
      } else {
        headToChain[chain.headPosition] = chain;
        chain.members.forEach(function (member) { collapsedToRep[member.position] = chain.headPosition; });
      }
    });
    graphModel.collapsedPositionToRepresentative = collapsedToRep;
    graphModel.positionToExpandedChainHead = expandedToHead;

    var maximumCost = maximumNodeCost(shownRecords.filter(function (rec) {
      return collapsedToRep[rec.position] === undefined;
    }));
    Object.keys(headToChain).forEach(function (headKey) {
      var chainCost = headToChain[headKey].members.reduce(function (sum, member) {
        return sum + graphView.describeNodeCost(member).microseconds;
      }, 0);
      maximumCost = Math.max(maximumCost, chainCost);
    });

    var elements = [];
    shownRecords.forEach(function (nodeRecord) {
      var repPos = collapsedToRep[nodeRecord.position];
      if (repPos === undefined) {
        elements.push(nodeElement(nodeRecord, maximumCost, graphModel.gpuCoreCount));
      } else if (repPos === nodeRecord.position) {
        elements.push(collapsedChainElement(headToChain[repPos], maximumCost, graphModel.gpuCoreCount));
      }
    });

    var edgeAccumulator = new Map();
    shownRecords.forEach(function (nodeRecord) {
      var targetRep = collapsedToRep[nodeRecord.position] !== undefined
        ? collapsedToRep[nodeRecord.position] : nodeRecord.position;
      var crossStreamPositions = new Set(nodeRecord.cross_stream_input_positions || []);
      new Set(nodeRecord.input_positions || []).forEach(function (producerPosition) {
        var producerRecord = graphModel.positionToNode[producerPosition];
        if (!producerRecord || (memberSet && !memberSet.has(producerPosition))) { return; }
        var sourceRep = collapsedToRep[producerPosition] !== undefined
          ? collapsedToRep[producerPosition] : producerPosition;
        if (sourceRep === targetRep) { return; }
        var edgeKey = sourceRep + "_" + targetRep;
        var existing = edgeAccumulator.get(edgeKey);
        if (!existing) {
          edgeAccumulator.set(edgeKey, {
            id: "e" + edgeKey, source: "n" + sourceRep, target: "n" + targetRep,
            bytes: producerRecord.output_bytes, isCrossStream: crossStreamPositions.has(producerPosition),
            seenProducers: new Set([producerPosition])
          });
        } else {
          if (!existing.seenProducers.has(producerPosition)) {
            existing.seenProducers.add(producerPosition);
            existing.bytes += producerRecord.output_bytes;
          }
          existing.isCrossStream = existing.isCrossStream || crossStreamPositions.has(producerPosition);
        }
      });
    });
    edgeAccumulator.forEach(function (edgeData) {
      delete edgeData.seenProducers;
      elements.push({ group: "edges", data: edgeData });
    });
    return elements;
  };

  // A stage's members' launches: how many leave GPU cores idle, and the
  // lowest coverage among them, so the overview points at the stages to open.
  function summarizeStageLaunches(graphModel, stageRecord) {
    var stageLaunches = { underfillingLaunchCount: 0, lowestCoverage: -1 };
    stageRecord.node_positions.forEach(function (position) {
      var nodeRecord = graphModel.positionToNode[position];
      var launches = nodeRecord ? graphView.describeNodeLaunches(nodeRecord, graphModel.gpuCoreCount) : null;
      if (launches === null) { return; }
      stageLaunches.underfillingLaunchCount += launches.underfillingLaunchCount;
      if (launches.lowestCoverage >= 0) {
        stageLaunches.lowestCoverage = stageLaunches.lowestCoverage < 0
          ? launches.lowestCoverage : Math.min(stageLaunches.lowestCoverage, launches.lowestCoverage);
      }
    });
    return stageLaunches;
  }

  function stageElement(stageRecord, maximumCost, graphModel) {
    var computeMicroseconds = typeof stageRecord.compute_us === "number" ? stageRecord.compute_us : 0;
    var stageName = stageRecord.stage_name || "stage " + stageRecord.stage_position;
    var stageLaunches = summarizeStageLaunches(graphModel, stageRecord);
    var underfillingCount = stageLaunches.underfillingLaunchCount;
    return { group: "nodes", data: {
      id: "s" + stageRecord.stage_position, kind: "stage", order: stageRecord.stage_position,
      stagePosition: stageRecord.stage_position,
      caption: stageName + "\n" + stageRecord.node_positions.length + " nodes · gpu " +
               graphView.formatMicroseconds(computeMicroseconds) +
               (underfillingCount > 0 ? "\n⚠ " + underfillingCount + (underfillingCount === 1 ? " launch" : " launches") +
                " leave cores idle" : ""),
      cost: computeMicroseconds, costShare: maximumCost > 0 ? computeMicroseconds / maximumCost : 0,
      classification: stageRecord.classification, streamIndex: stageRecord.stream_index,
      lowestCoverage: stageLaunches.lowestCoverage, cannotFillGpu: underfillingCount > 0,
      searchText: stageName.toLowerCase(), width: Math.max(172, 8 * stageName.length),
      height: underfillingCount > 0 ? 64 : 50
    } };
  }

  // Calls visitor(producerPosition, consumerPosition, bytes) once per
  // producer → consumer pair, in document order.
  function forEachDataEdge(graphModel, visitor) {
    graphModel.nodeRecords.forEach(function (nodeRecord) {
      new Set(nodeRecord.input_positions || []).forEach(function (producerPosition) {
        var producerRecord = graphModel.positionToNode[producerPosition];
        if (producerRecord) { visitor(producerPosition, nodeRecord.position, producerRecord.output_bytes); }
      });
    });
  }

  // One block per stage, and one edge per pair of stages that pass data,
  // carrying the bytes summed over every producer → consumer pair.
  graphView.buildStageElements = function (graphModel) {
    var maximumCost = graphModel.stageRecords.reduce(function (maximum, stageRecord) {
      return Math.max(maximum, typeof stageRecord.compute_us === "number" ? stageRecord.compute_us : 0);
    }, 0);
    var elements = graphModel.stageRecords.map(function (stageRecord) {
      return stageElement(stageRecord, maximumCost, graphModel);
    });
    var stagePairToBytes = new Map();
    forEachDataEdge(graphModel, function (producerPosition, consumerPosition, byteCount) {
      var producerStage = graphModel.nodeToStage[producerPosition];
      var consumerStage = graphModel.nodeToStage[consumerPosition];
      if (producerStage === undefined || consumerStage === undefined || producerStage === consumerStage) { return; }
      var pairKey = producerStage + "_" + consumerStage;
      stagePairToBytes.set(pairKey, (stagePairToBytes.get(pairKey) || 0) + byteCount);
    });
    stagePairToBytes.forEach(function (byteCount, pairKey) {
      var stagePositions = pairKey.split("_");
      elements.push({ group: "edges", data: { id: "se" + pairKey, source: "s" + stagePositions[0],
        target: "s" + stagePositions[1], bytes: byteCount, isCrossStream: false } });
    });
    return elements;
  };

  function ghostElement(graphModel, neighbourStage, isUpstream) {
    var stageRecord = graphModel.stageRecords[neighbourStage];
    return { group: "nodes", data: {
      id: (isUpstream ? "from" : "to") + neighbourStage, kind: "ghost", stagePosition: neighbourStage,
      order: isUpstream ? -1 : Number.MAX_SAFE_INTEGER,
      caption: (isUpstream ? "from " : "to ") + (stageRecord.stage_name || "stage " + neighbourStage),
      cost: 0, costShare: 0, lowestCoverage: -1, cannotFillGpu: false, searchText: "", width: 128, height: 28 } };
  }

  // A stage's own nodes, plus one ghost per neighbouring stage it reads from
  // or feeds, so the drill-down shows where data enters and leaves.
  graphView.buildStageDrillDownElements = function (graphModel, stagePosition) {
    var memberPositions = graphModel.stageRecords[stagePosition].node_positions;
    var elements = graphView.buildNodeElements(graphModel, memberPositions);
    var memberSet = new Set(memberPositions);
    var addedIds = new Set();
    function addOnce(element) {
      if (!addedIds.has(element.data.id)) { addedIds.add(element.data.id); elements.push(element); }
    }
    var collapsedToRep = graphModel.collapsedPositionToRepresentative || {};
    function repOf(pos) { return collapsedToRep[pos] !== undefined ? collapsedToRep[pos] : pos; }
    forEachDataEdge(graphModel, function (producerPosition, consumerPosition) {
      var isConsumerInside = memberSet.has(consumerPosition);
      var neighbourStage = graphModel.nodeToStage[isConsumerInside ? producerPosition : consumerPosition];
      if (memberSet.has(producerPosition) === isConsumerInside || neighbourStage === undefined) { return; }
      var ghost = ghostElement(graphModel, neighbourStage, isConsumerInside);
      addOnce(ghost);
      var sourceId = isConsumerInside ? ghost.data.id : "n" + repOf(producerPosition);
      var targetId = isConsumerInside ? "n" + repOf(consumerPosition) : ghost.data.id;
      addOnce({ group: "edges", data: { id: "g" + sourceId + "_" + targetId, source: sourceId,
        target: targetId, bytes: 0, isCrossStream: false, isGhostEdge: true } });
    });
    return elements;
  };

  // True when the edges join each stage only to the next one in dispatch
  // order (a decoder's layers): a layered layout would then draw one tall
  // column, too small to read once it is fitted to the screen.
  graphView.isSimpleStageChain = function (stageElements) {
    var stageCount = stageElements.filter(function (element) { return element.group === "nodes"; }).length;
    var edges = stageElements.filter(function (element) { return element.group === "edges"; });
    return stageCount > 1 && edges.length === stageCount - 1 && edges.every(function (edge) {
      return Number(edge.data.target.slice(1)) === Number(edge.data.source.slice(1)) + 1;
    });
  };

  // Positions for a chain laid out as a snake: left to right along the
  // first row, right to left along the next, so every edge joins two
  // neighbouring tiles and the whole chain fits a wide screen.
  graphView.snakePositions = function (tileCount, columnCount, columnPitch, rowPitch) {
    var columns = Math.max(1, Math.min(columnCount, tileCount));
    var positions = [];
    for (var tileIndex = 0; tileIndex < tileCount; tileIndex += 1) {
      var rowIndex = Math.floor(tileIndex / columns);
      var placeInRow = tileIndex % columns;
      var columnIndex = rowIndex % 2 === 0 ? placeInRow : columns - 1 - placeInRow;
      positions.push({ x: columnIndex * columnPitch, y: rowIndex * rowPitch });
    }
    return positions;
  };

  // The most expensive dependency chain: the longest path by cost through a
  // DAG. `orderedNodes` must be topologically ordered ({id, cost}), which
  // document positions are, so one pass suffices.
  graphView.findMostExpensiveChain = function (orderedNodes, nodeIdToProducerIds) {
    var nodeIdToBest = new Map();
    var bestEnd = null;
    orderedNodes.forEach(function (graphNode) {
      var bestIncoming = null;
      (nodeIdToProducerIds[graphNode.id] || []).forEach(function (producerId) {
        var producerBest = nodeIdToBest.get(producerId);
        if (producerBest && (!bestIncoming || producerBest.total > bestIncoming.total)) { bestIncoming = producerBest; }
      });
      var chainEnd = { total: (bestIncoming ? bestIncoming.total : 0) + graphNode.cost,
                       previous: bestIncoming, id: graphNode.id };
      nodeIdToBest.set(graphNode.id, chainEnd);
      if (!bestEnd || chainEnd.total > bestEnd.total) { bestEnd = chainEnd; }
    });
    var chainIds = [];
    for (var chainLink = bestEnd; chainLink; chainLink = chainLink.previous) { chainIds.unshift(chainLink.id); }
    return { nodeIds: chainIds, totalMicroseconds: bestEnd ? bestEnd.total : 0 };
  };

  // Parses a comma-separated list of non-negative node positions from an
  // advisor button's data-advisor-nodes attribute into unique sorted integers.
  graphView.parseNodePositionList = function (rawText) {
    if (typeof rawText !== "string" || !rawText.trim()) { return []; }
    var seenPositions = new Set();
    var positions = [];
    rawText.split(",").forEach(function (token) {
      var trimmed = token.trim();
      if (!/^\d+$/.test(trimmed)) { return; }
      var parsed = Number(trimmed);
      if (!seenPositions.has(parsed)) { seenPositions.add(parsed); positions.push(parsed); }
    });
    return positions;
  };
})(typeof window !== "undefined" ? window : globalThis);
