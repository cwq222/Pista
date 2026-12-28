package com.pista.spark.sql.batch

import com.pista.spark.errors.{PistaConfigException, PistaErrors}
import org.apache.spark.internal.Logging
import org.apache.spark.ml.feature.{Imputer, MinMaxScaler, StandardScaler, StringIndexer, VectorAssembler}
import org.apache.spark.ml.functions.array_to_vector
import org.apache.spark.ml.linalg.SQLDataTypes
import org.apache.spark.ml.param.{DoubleParam, FloatParam, Param, Params}
import org.apache.spark.ml.{Estimator, PipelineStage, Transformer}
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.{array, col, lit, when}
import org.apache.spark.sql.types.{DoubleType, NumericType}

import scala.util.control.NonFatal

private[batch] final case class MllibStageSpec(name: String, params: Map[String, String])

private[batch] final class MllibStage(val name: String, private val applyFn: DataFrame => DataFrame) {
  def apply(df: DataFrame): DataFrame = applyFn(df)
}

private[batch] object MllibStages extends Logging {
  private val builders: Map[String, () => Params] = Map(
    "Imputer" -> (() => new Imputer()),
    "StringIndexer" -> (() => new StringIndexer()),
    "VectorAssembler" -> (() => new VectorAssembler()),
    "StandardScaler" -> (() => new StandardScaler()),
    "MinMaxScaler" -> (() => new MinMaxScaler()))

  val supportedOperators: Seq[String] = builders.keys.toSeq.sorted

  private val scalerOperators = Set("StandardScaler", "MinMaxScaler")

  def build(specs: Seq[MllibStageSpec]): Seq[MllibStage] =
    specs.zipWithIndex.map { case (spec, index) => buildStage(spec, index + 1) }

  private def buildStage(spec: MllibStageSpec, stageNumber: Int): MllibStage = {
    val builder = builders.getOrElse(spec.name, throw invalid(stageNumber,
      s"name must be one of ${supportedOperators.mkString(", ")}"))
    val params = builder()
    spec.params.foreach { case (name, json) =>
      val param = try params.getParam(name) catch {
        case NonFatal(_) => throw invalid(stageNumber,
          s"parameter is not defined for ${spec.name}; available parameters: " +
            s"${params.params.map(_.name).sorted.mkString(", ")}")
      }
      val value = try param.jsonDecode(decodeJson(param, json)) catch {
        case NonFatal(_) => throw invalid(stageNumber,
          s"parameter ${param.name} has an invalid value or type")
      }
      try params.set[Any](param, value) catch {
        case NonFatal(_) => throw invalid(stageNumber,
          s"parameter ${param.name} is not valid for ${spec.name}")
      }
    }
    if (spec.name == "StandardScaler" && !spec.params.contains("withMean")) {
      params.asInstanceOf[StandardScaler].setWithMean(true)
    }
    if (scalerOperators.contains(spec.name)) {
      val inputCol = requiredStringParam(params, "inputCol", spec.name, stageNumber)
      val outputCol = requiredStringParam(params, "outputCol", spec.name, stageNumber)
      new MllibStage(spec.name, df =>
        applyScaler(spec.name, params, inputCol, outputCol, stageNumber, df))
    } else {
      val stage = params.asInstanceOf[PipelineStage]
      new MllibStage(spec.name, df => applySparkStage(stage, df, stageNumber))
    }
  }

  def apply(df: DataFrame, stages: Seq[MllibStage]): DataFrame = {
    if (stages.isEmpty) {
      df
    } else {
      logInfo(s"Applying MLlib stages: ${stages.map(_.name).mkString(", ")}")
      stages.foldLeft(df) { (current, stage) => stage(current) }
    }
  }

  private def applySparkStage(stage: PipelineStage, df: DataFrame, stageNumber: Int): DataFrame =
    stage match {
      case transformer: Transformer => transformer.transform(df)
      case estimator: Estimator[_] =>
        val model = estimator.fit(df).asInstanceOf[Transformer]
        model.transform(df)
      case _ => throw invalid(stageNumber, "stage must be a Spark MLlib Transformer or Estimator")
    }

  private def applyScaler(
      operator: String,
      params: Params,
      inputCol: String,
      outputCol: String,
      stageNumber: Int,
      df: DataFrame): DataFrame = {
    val field = df.schema.fields.find(_.name == inputCol).getOrElse(
      throw invalid(stageNumber,
        s"input column for $operator is not present in the input schema"))
    field.dataType match {
      case _: NumericType =>
        applyScalarScaler(operator, params, inputCol, outputCol, stageNumber, df)
      case dataType if dataType == SQLDataTypes.VectorType =>
        applySparkStage(params.asInstanceOf[PipelineStage], df, stageNumber)
      case _ =>
        throw invalid(stageNumber,
          s"input column for $operator must be numeric or vector")
    }
  }

  private def applyScalarScaler(
      operator: String,
      params: Params,
      inputCol: String,
      outputCol: String,
      stageNumber: Int,
      df: DataFrame): DataFrame = {
    val nonNull = df.filter(col(inputCol).isNotNull)
    if (nonNull.isEmpty) {
      logWarning(s"MLlib stage $stageNumber ($operator) has no non-null values for $inputCol")
      return df.withColumn(outputCol, lit(null).cast(DoubleType))
    }
    val vectorCol = uniqueColumn(nonNull, s"__pista_mllib_${stageNumber}_vector")
    val vectors = nonNull.select(col("*"),
      array_to_vector(array(col(inputCol).cast(DoubleType))).as(vectorCol))
    val value = col(inputCol).cast(DoubleType)
    val nullValue = lit(null).cast(DoubleType)
    val scaled = params match {
      case scaler: StandardScaler =>
        val fitted = new StandardScaler()
          .setInputCol(vectorCol)
          .setOutputCol(uniqueColumn(vectors, s"__pista_mllib_${stageNumber}_scaled"))
          .setWithMean(scaler.getWithMean)
          .setWithStd(scaler.getWithStd)
          .fit(vectors)
        val mean = fitted.mean.toArray.head
        val std = fitted.std.toArray.head
        if (scaler.getWithMean && scaler.getWithStd) {
          if (std == 0.0) lit(0.0) else (value - lit(mean)) / lit(std)
        } else if (scaler.getWithMean) {
          value - lit(mean)
        } else if (scaler.getWithStd) {
          if (std == 0.0) lit(0.0) else value / lit(std)
        } else {
          value
        }
      case scaler: MinMaxScaler =>
        val fitted = new MinMaxScaler()
          .setInputCol(vectorCol)
          .setOutputCol(uniqueColumn(vectors, s"__pista_mllib_${stageNumber}_scaled"))
          .setMin(scaler.getMin)
          .setMax(scaler.getMax)
          .fit(vectors)
        val originalMin = fitted.originalMin.toArray.head
        val originalMax = fitted.originalMax.toArray.head
        val range = originalMax - originalMin
        if (range != 0.0)
          (value - lit(originalMin)) *
            lit((scaler.getMax - scaler.getMin) / range) + lit(scaler.getMin)
        else
          lit((scaler.getMin + scaler.getMax) / 2)
      case _ => throw invalid(stageNumber, s"$operator is not a supported scaler")
    }
    df.withColumn(outputCol, when(col(inputCol).isNull, nullValue).otherwise(scaled))
  }

  private def requiredStringParam(
      params: Params,
      name: String,
      operator: String,
      stageNumber: Int): String = {
    val value = try {
      val param = params.getParam(name)
      params.get(param).collect { case text: String if text.trim.nonEmpty => text.trim }
    } catch {
      case NonFatal(_) => None
    }
    value.getOrElse(throw invalid(stageNumber,
      s"parameter $name is required for $operator"))
  }

  private def uniqueColumn(df: DataFrame, base: String): String = {
    val existing = df.schema.fieldNames.toSet
    var candidate = base
    var suffix = 1
    while (existing.contains(candidate)) {
      candidate = s"${base}_$suffix"
      suffix += 1
    }
    candidate
  }

  private def decodeJson(param: Param[Any], json: String): String = {
    val floating = classOf[DoubleParam].isAssignableFrom(param.getClass) ||
      classOf[FloatParam].isAssignableFrom(param.getClass)
    if (floating && json.matches("-?(0|[1-9][0-9]*)")) json + ".0" else json
  }

  private def invalid(stageNumber: Int, reason: String): PistaConfigException =
    PistaErrors.pipelineMllibInvalidError(stageNumber, reason)
}
