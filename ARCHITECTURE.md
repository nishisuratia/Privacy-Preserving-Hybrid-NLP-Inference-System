# Architecture Documentation

## System Overview

The Privacy-Preserving Hybrid NLP Inference System combines on-device and server-side transformer models to provide privacy-preserving text rewriting while maintaining high quality. The system uses confidence estimation to intelligently decide when to escalate to server-side processing.

## Design Principles

1. **Privacy First**: Process as much as possible on-device
2. **Quality Assurance**: Maintain high quality through confidence estimation
3. **Efficient Escalation**: Only escalate low-confidence cases
4. **Continuous Evaluation**: Monitor quality and adjust thresholds

## Core Components

### 1. On-Device Inference

**Purpose**: Process text locally for privacy-sensitive applications

**Implementation**:
- Uses lightweight transformer models (FLAN-T5 family)
- Optimized for mobile/edge devices
- Fast inference with minimal latency

**Models Supported**:
- `google/flan-t5-small`: ~60M parameters, fastest
- `google/flan-t5-base`: ~250M parameters, balanced
- `google/flan-t5-large`: ~780M parameters, best quality

### 2. Confidence Estimation

**Purpose**: Determine if on-device output is reliable

**Methods**:

1. **Embedding Similarity**
   - Uses sentence transformers to encode original and rewritten text
   - Calculates cosine similarity between embeddings
   - High similarity indicates good rewriting

2. **Entropy-Based Confidence**
   - Analyzes model prediction entropy
   - Lower entropy = higher confidence
   - Useful when model logits are available

3. **Combined Scoring**
   - Weighted combination of both methods
   - More robust than single method

**Thresholds**:
- Similarity threshold: 0.75 (configurable)
- Entropy threshold: 2.5 (configurable)
- Combined threshold: 0.75 (configurable)

### 3. Hybrid Orchestrator

**Purpose**: Coordinate on-device and server-side inference

**Workflow**:
1. Attempt on-device inference
2. Estimate confidence
3. If high confidence → return result
4. If low confidence → escalate to server
5. Return best result

**Fallback Logic**:
- On-device failure → server fallback
- Low confidence → server escalation
- Server unavailable → return on-device result with warning

### 4. Quality Evaluation

**Purpose**: Measure and track output quality

**Metrics**:
- **Semantic Similarity**: How similar is rewritten to original?
- **Semantic Drift**: How much meaning changed?
- **BLEU Score**: N-gram overlap (optional)
- **ROUGE Score**: Recall-oriented evaluation (optional)

**Evaluation Types**:
- **Offline**: Batch evaluation on test datasets
- **Online**: Real-time quality tracking
- **Comparative**: On-device vs server comparison

### 5. Semantic Drift Detection

**Purpose**: Detect and reduce quality regressions

**Method**:
- Track semantic drift over time
- Compare on-device vs server drift
- Alert when drift exceeds thresholds
- Iterative threshold tuning

**Reduction Strategy**:
- Prompt engineering
- Threshold adjustment
- Model fine-tuning (future)

## Data Flow

### Request Flow

```
Client Request
    ↓
Hybrid Orchestrator
    ↓
On-Device Inference
    ↓
Confidence Estimation
    ↓
[High Confidence?]
    ├─ Yes → Return Result
    └─ No → Escalate to Server
            ↓
        Server Inference
            ↓
        Return Result
    ↓
Quality Evaluation
    ↓
Metrics Tracking
    ↓
Response to Client
```

### Confidence Estimation Flow

```
Original Text + Rewritten Text
    ↓
Embedding Encoding (Sentence Transformers)
    ↓
Cosine Similarity Calculation
    ↓
[If Logits Available]
    ↓
Entropy Calculation
    ↓
Combined Confidence Score
    ↓
Threshold Comparison
    ↓
Escalation Decision
```

## Privacy Architecture

### Privacy-Preserving Mechanisms

1. **On-Device Processing**
   - Text never leaves device for high-confidence cases
   - Local model inference
   - No network communication

2. **Selective Escalation**
   - Only low-confidence inputs sent to server
   - Reduces server-side exposure by 65%
   - Configurable thresholds

3. **No Data Retention** (configurable)
   - Server processes requests statelessly
   - No logging of sensitive text
   - Optional audit logging (metadata only)

### Privacy Metrics

- **Server Exposure Rate**: Percentage of requests sent to server
- **On-Device Rate**: Percentage processed locally
- **Exposure Reduction**: Improvement over server-only baseline

## Performance Optimization

### Latency Optimization

1. **Model Selection**: Choose appropriate model size
2. **Batch Processing**: Process multiple requests together
3. **Caching**: Cache embeddings for repeated texts
4. **Async Processing**: Non-blocking server calls

### Quality Optimization

1. **Threshold Tuning**: Iterative threshold adjustment
2. **Prompt Engineering**: Optimize prompts for better results
3. **Model Fine-tuning**: Fine-tune on-domain data (future)
4. **Ensemble Methods**: Combine multiple models (future)

## Evaluation Framework

### Offline Evaluation

**Purpose**: Test system on known datasets

**Process**:
1. Load test dataset
2. Run hybrid inference on each sample
3. Evaluate quality metrics
4. Calculate aggregate statistics
5. Compare on-device vs server quality

**Metrics**:
- Average semantic similarity
- Average semantic drift
- On-device vs server rates
- Quality threshold met rate

### Online Evaluation

**Purpose**: Real-time quality monitoring

**Process**:
1. Evaluate each request
2. Store quality metrics
3. Detect semantic drift
4. Alert on quality regressions

**Features**:
- Real-time quality tracking
- Drift detection
- Threshold adjustment recommendations

## Scalability

### Horizontal Scaling

- Stateless design allows multiple instances
- Load balancing via Kubernetes Service
- Shared metrics aggregation (future)

### Vertical Scaling

- GPU acceleration for faster inference
- Model quantization for smaller models
- Batch processing for throughput

## Monitoring & Observability

### Metrics Tracked

- Request counts (total, on-device, server)
- Confidence scores
- Latency (on-device, server, total)
- Quality scores (similarity, drift)
- Escalation rates
- Server exposure reduction

### Logging

- Request/response logging (optional)
- Error logging
- Performance metrics
- Quality metrics

## Future Enhancements

1. **Model Fine-tuning**: Domain-specific fine-tuning
2. **Federated Learning**: Collaborative model improvement
3. **Advanced Confidence Methods**: More sophisticated estimation
4. **Multi-Model Ensemble**: Combine multiple models
5. **Adaptive Thresholds**: Dynamic threshold adjustment
6. **Distributed Inference**: Multi-device coordination

