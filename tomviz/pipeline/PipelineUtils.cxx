/* This source file is part of the Tomviz project, https://tomviz.org/.
   It is released under the 3-Clause BSD License, see "LICENSE". */

#include "PipelineUtils.h"

#include "InputPort.h"
#include "Link.h"
#include "Node.h"
#include "OutputPort.h"
#include "Pipeline.h"
#include "PortType.h"
#include "SinkGroupNode.h"
#include "SinkNode.h"
#include "SourceNode.h"
#include "TransformNode.h"
#include "sinks/LegacyModuleSink.h"

namespace tomviz {
namespace pipeline {

OutputPort* findBranchTip(Node* node)
{
  if (!node) {
    return nullptr;
  }

  // If it's a sink or sink group, step upstream to the node feeding it
  Node* start = node;
  while (dynamic_cast<SinkNode*>(start) ||
         dynamic_cast<SinkGroupNode*>(start)) {
    auto upstream = start->upstreamNodes();
    if (upstream.isEmpty()) {
      return nullptr;
    }
    start = upstream.first();
  }

  if (start->outputPorts().isEmpty()) {
    return nullptr;
  }

  OutputPort* tip = start->outputPorts()[0];

  // Walk downstream through transforms to the end of this branch.
  // SinkGroupNode is treated as terminal (not followed).
  Node* current = start;
  while (true) {
    TransformNode* nextTransform = nullptr;
    for (auto* downstream : current->downstreamNodes()) {
      if (dynamic_cast<SinkGroupNode*>(downstream)) {
        continue; // skip sink groups
      }
      if (auto* xf = dynamic_cast<TransformNode*>(downstream)) {
        nextTransform = xf;
        break;
      }
    }
    if (!nextTransform || nextTransform->outputPorts().isEmpty()) {
      break;
    }
    tip = nextTransform->outputPorts()[0];
    current = nextTransform;
  }

  return tip;
}

OutputPort* feedingSourcePort(OutputPort* port)
{
  if (!port || dynamic_cast<SourceNode*>(port->node())) {
    return port;
  }
  return feedingSourcePort(port->node());
}

OutputPort* feedingSourcePort(Node* node)
{
  if (!node) {
    return nullptr;
  }
  if (dynamic_cast<SourceNode*>(node)) {
    return node->outputPorts().isEmpty() ? nullptr
                                         : node->outputPorts().first();
  }
  // Pipelines are acyclic (createLink refuses a cycle), so this ends
  for (auto* input : node->inputPorts()) {
    if (input->link()) {
      return feedingSourcePort(input->link()->from());
    }
  }
  return nullptr;
}

OutputPort* findTipOutputPort(Pipeline* pipeline, Node* contextNode)
{
  if (!pipeline) {
    return nullptr;
  }

  // If we have context, find the tip of the branch containing that node
  if (contextNode && pipeline->nodes().contains(contextNode)) {
    auto* tip = findBranchTip(contextNode);
    if (tip) {
      return tip;
    }
  }

  // Fallback: first source's branch
  for (auto* node : pipeline->nodes()) {
    if (auto* src = dynamic_cast<SourceNode*>(node)) {
      return findBranchTip(src);
    }
  }

  return nullptr;
}

OutputPort* sinkAttachPort(Pipeline* pipeline, OutputPort* targetPort,
                           InputPort* input)
{
  if (!pipeline || !targetPort || !input ||
      !isPortTypeCompatible(targetPort->type(), input->acceptedTypes())) {
    return nullptr;
  }

  // The target port is a group's own passthrough (the group is what's
  // selected): connect straight to it.
  if (qobject_cast<SinkGroupNode*>(targetPort->node())) {
    return targetPort;
  }

  // A compatible group already hangs off the target port: reuse its
  // matching passthrough.
  for (auto* link : targetPort->links()) {
    auto* group = qobject_cast<SinkGroupNode*>(link->to()->node());
    if (!group) {
      continue;
    }
    int idx = group->inputPorts().indexOf(link->to());
    if (idx >= 0 && idx < group->outputPorts().size() &&
        isPortTypeCompatible(group->outputPorts()[idx]->type(),
                             input->acceptedTypes())) {
      return group->outputPorts()[idx];
    }
  }

  auto* group = new SinkGroupNode();
  PortType groupType = isVolumeType(targetPort->type())
                         ? PortType::ImageData
                         : targetPort->type();
  group->addPassthrough(targetPort->name(), groupType);
  pipeline->addNode(group);
  pipeline->createLink(targetPort, group->inputPorts()[0]);
  return group->outputPorts()[0];
}

OutputPort* dataPort(OutputPort* port, const Link* skip)
{
  while (port) {
    auto* group = qobject_cast<SinkGroupNode*>(port->node());
    if (!group) {
      break;
    }
    int idx = group->outputPorts().indexOf(port);
    if (idx < 0 || idx >= group->inputPorts().size()) {
      break;
    }
    auto* link = group->inputPorts()[idx]->link();
    if (!link || link == skip) {
      break;
    }
    port = link->from();
  }
  return port;
}

namespace {

void collectDisplays(OutputPort* port, const Link* skip,
                     QSet<LegacyModuleSink*>& out)
{
  for (auto* link : port->links()) {
    if (link == skip || !link->to()) {
      continue;
    }
    auto* node = link->to()->node();
    if (auto* sink = qobject_cast<LegacyModuleSink*>(node)) {
      out.insert(sink);
    } else if (auto* group = qobject_cast<SinkGroupNode*>(node)) {
      int idx = group->inputPorts().indexOf(link->to());
      if (idx >= 0 && idx < group->outputPorts().size()) {
        collectDisplays(group->outputPorts()[idx], skip, out);
      }
    }
  }
}

// An input of a transform that the operator marks as a reference image.
// Other inputs, the first one or not, carry data the user works on.
bool isReferenceInput(InputPort* input)
{
  return input && input->isReference() &&
         qobject_cast<TransformNode*>(input->node());
}

} // namespace

QSet<LegacyModuleSink*> displaysOf(OutputPort* port, const Link* skip)
{
  QSet<LegacyModuleSink*> result;
  if (port) {
    collectDisplays(port, skip, result);
  }
  return result;
}

QList<LegacyModuleSink*> hideDisplaysOfReferenceInput(Link* link)
{
  QList<LegacyModuleSink*> hidden;
  if (!link || !isReferenceInput(link->to())) {
    return hidden;
  }
  auto* port = dataPort(link->from());
  if (!port) {
    return hidden;
  }
  // Leave it alone if it also feeds a transform's other inputs: then it
  // is data being worked on, not only a reference image.
  for (auto* other : port->links()) {
    auto* node = other->to() ? other->to()->node() : nullptr;
    if (qobject_cast<TransformNode*>(node) && !isReferenceInput(other->to())) {
      return hidden;
    }
  }
  for (auto* sink : displaysOf(port)) {
    if (sink->visibility()) {
      sink->setVisibility(false);
      hidden.append(sink);
    }
  }
  return hidden;
}

} // namespace pipeline
} // namespace tomviz
